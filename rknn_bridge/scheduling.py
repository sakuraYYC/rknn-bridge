"""One native dispatch per round. Arrival time includes all software queueing."""

import math
from pathlib import Path
import re
import statistics

from .deployment import verify_package
from .fingerprints import file_digest
from .json_input import canonical_digest, read_json
from .recipe import write_json_new


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def schedule_payload(packages, masks, budgets, output, rounds=20):
    path = Path(output).absolute()
    roots = [Path(p).absolute() for p in packages]
    if any(root.parent.resolve()!=path.parent.resolve() or root.is_symlink() for root in roots):
        raise ValueError("部署目录必须互不重复，且位于计划文件的同级目录。")
    return packaged_schedule(roots, [root.name for root in roots], masks, budgets, rounds)


def packaged_schedule(packages, names, masks, budgets, rounds):
    """Build the plan for sibling directories as they will appear in a deployment bundle."""
    if not 2 <= len(packages) <= 16 or type(rounds) is not int or not 1 <= rounds <= 1000:
        raise ValueError("需要 2–16 个部署目录和 1–1000 轮调度。")
    if not len(packages) == len(names) == len(masks) == len(budgets):
        raise ValueError("每个模型必须对应一个核心掩码和一个毫秒预算。")
    jobs, seen = [], set()
    for i, (package, name, mask, budget) in enumerate(zip(packages, names, masks, budgets, strict=True)):
        root = Path(package).absolute()
        if (root.is_symlink() or not isinstance(name,str) or not name or any(c in name for c in "/\\:\x00")
                or name in seen or name in (".", "..")):
            raise ValueError("部署目录必须互不重复，且位于计划文件的同级目录。")
        if type(mask) is not int or mask not in (1, 2, 3, 4, 7) or not _finite(budget) or budget <= 0:
            raise ValueError("RK3588 可用掩码为 1、2、3、4、7，预算必须大于零。")
        manifest = verify_package(root)
        if manifest["target"] != "rk3588" or (root / "field-block.json").exists():
            raise ValueError("同芯调度只接受已验收的 RK3588 部署包。")
        seen.add(name)
        jobs.append({"package": name, "mask": mask, "budget_ms": budget, "order": i,
                     "stamp_sha256": file_digest(root / "stamp.json")})
    return {"schema_version": 1, "kind": "schedule", "target": "rk3588", "rounds": rounds, "jobs": jobs}


def schedule(packages, masks, budgets, output, rounds=20):
    return write_json_new(output, schedule_payload(packages, masks, budgets, output, rounds))


def _plan(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1024 * 1024:
        raise ValueError("调度计划文件无效。")
    plan = read_json(path)
    jobs = plan["jobs"]
    if (not isinstance(jobs, list) or not 2 <= len(jobs) <= 16
            or any(not isinstance(j["package"], str) or not j["package"] or j["package"] in (".", "..")
                   or any(c in j["package"] for c in "/\\:\x00") for j in jobs)):
        raise ValueError("调度计划需要同级的本地部署目录。")
    packages = [Path(path).parent / j["package"] for j in jobs]
    actual = schedule_payload(packages, [j["mask"] for j in jobs], [j["budget_ms"] for j in jobs],
                              path, plan["rounds"])
    if canonical_digest(actual) != canonical_digest(plan):
        raise ValueError("调度计划与当前验收戳、执行顺序或芯片不一致。")
    return (plan, file_digest(path), [file_digest(p / "recommended.rknn") for p in packages],
            [read_json(p / "contract.json")["samples"][0]["sample"] for p in packages])


def summarize_schedule(path, result):
    return _summarize(*_plan(Path(path)), Path(result))


def _summarize(plan, plan_digest, artifacts, sampled, result, *, require_sample=False):
    if result.is_symlink() or not result.is_file() or result.stat().st_size > 32 * 1024 * 1024:
        raise ValueError("板端调度日志缺失或过大。")
    log = read_json(result)
    if require_sample and "schema_version" not in log:
        raise ValueError("交替复测要求带样本编号的原生运行器日志。")
    if (log.get("kind") != "schedule_run" or log.get("schedule_sha256") != plan_digest
            or type(log.get("schema_version", 1)) is not int or log.get("schema_version", 1) != 1
            or len(log["rounds"]) != plan["rounds"] or len(log["jobs"]) != len(plan["jobs"])
            or not log["rounds"] or any(len(r) != len(plan["jobs"]) for r in log["rounds"])):
        raise ValueError("板端日志与调度计划不一致。")
    summary = []
    for i, spec in enumerate(plan["jobs"]):
        played = log["jobs"][i]
        if (any(played.get(k) != spec[k] for k in ("package", "stamp_sha256", "mask", "budget_ms"))
                or type(played["mask"]) is not int or not _finite(played["budget_ms"])
                or played.get("artifact_sha256") != artifacts[i]
                or not _finite(played["load_ms"])):
            raise ValueError("板端任务与模型顺序、预算或核心掩码不一致。")
        rows = [r[i] for r in log["rounds"]]
        late = []
        for j, row in enumerate(rows, 1):
            if "schema_version" in log or "sample" in row:
                if type(row.get("sample")) is not int or row["sample"] != sampled[i]:
                    raise ValueError("调度实测样本编号与部署包首组输入不一致。")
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
    return {"kind": "schedule_summary", "schema_version": 1, "schedule_sha256": plan_digest,
            "runtime_sha256": file_digest(result), "rounds": plan["rounds"], "jobs": summary,
            "overlap": any(a["mask"] & b["mask"] for i, a in enumerate(summary) for b in summary[:i]),
            "timeouts": sum(len(row["timeout_rounds"]) for row in summary)}


def _aggregate(runs, index):
    jobs = [r["jobs"][index] for r in runs]
    times = sorted(t["total_ms"] for j in jobs for t in j["timings"])
    late = [len(j["timeout_rounds"]) for j in jobs]
    return {"mask": jobs[0]["mask"], "timeouts": sum(late), "timeouts_by_pair": late,
            "mean_queue_ms": statistics.mean(j["mean_queue_ms"] for j in jobs),
            "p95_total_ms": times[math.ceil(0.95 * len(times)) - 1]}


def compare_schedules(fleet, runs=None):
    """Recheck alternating AB/BA logs using a single validated snapshot of each plan."""
    root = Path(fleet)
    runs = Path(runs) if runs is not None else root / "pairs"
    return compare_verified([_plan(root / name) for name in ("same.json", "schedule.json")], runs)


def compare_verified(plans, runs, *, capture=None):
    """Recompute every run using already verified plans, model digests and sample IDs."""
    index = runs / "index.json"
    if runs.is_symlink() or index.is_symlink() or not index.is_file() or index.stat().st_size > 65536:
        raise ValueError("缺少完整的成对调度日志索引。")
    doc = read_json(index)
    count = doc["pairs"]
    if (doc["kind"] != "schedule_pairs" or type(doc["schema_version"]) is not int or doc["schema_version"] != 1
            or type(count) is not int or not 2 <= count <= 32 or count % 2
            or not isinstance(doc["runs"], list) or len(doc["runs"]) != 2 * count
            or not re.fullmatch("[0-9a-f]{64}", doc["runner_sha256"])):
        raise ValueError("调度需要 2–32 组完整且数量为偶数的交替复测。")
    base, other = [p[0] for p in plans]
    left, right = ([j["mask"] for j in p["jobs"]] for p in (base, other))
    if (base["rounds"] != other["rounds"] or len(left) != len(right)
            or any(a != dict(b, mask=a["mask"]) for a, b in zip(base["jobs"], other["jobs"], strict=True))
            or len(set(left)) != 1 or left[0] not in (1, 2, 4)
            or any(a & b for i, a in enumerate(right) for b in right[:i])
            or doc["plans"] != [p[1] for p in plans]):
        raise ValueError("只能比较同核和分核。模型、验收戳、顺序、预算和轮数须一致。")
    seen, groups = set(), [[], []]
    for pos, desc in enumerate(doc["runs"]):
        pair, slot = divmod(pos, 2)
        arm = (pair + slot) % 2
        result = runs / f"{pair + 1:02}-{arm}.json"
        summary = _summarize(*plans[arm], result, require_sample=True)
        digest = summary["runtime_sha256"]
        expected = {"pair": pair + 1, "arm": arm, "sha256": digest}
        if canonical_digest(desc) != canonical_digest(expected) or digest in seen:
            raise ValueError("复测次序、日志指纹不一致或日志重复。")
        seen.add(digest)
        groups[arm].append(summary)
    if capture is not None:
        capture.extend(groups)
    return comparison_summary(base, groups, file_digest(index), doc)


def comparison_summary(base, groups, index_digest, doc):
    """Per-arm statistics shared by verified raw logs and the read-only timing replay."""
    jobs = []
    for i, job in enumerate(base["jobs"]):
        same, split = [_aggregate(group, i) for group in groups]
        jobs.append({"package": job["package"], "budget_ms": job["budget_ms"],
                     "stamp_sha256": job["stamp_sha256"], "same": same, "disjoint": split})
    return {"kind": "schedule_comparison", "schema_version": 1, "pairs": doc["pairs"],
            "rounds": base["rounds"], "jobs": jobs, "index_sha256": index_digest,
            "runner_sha256": doc["runner_sha256"], "plans": doc["plans"],
            "timeouts": sum(j[arm]["timeouts"] for j in jobs for arm in ("same", "disjoint"))}
