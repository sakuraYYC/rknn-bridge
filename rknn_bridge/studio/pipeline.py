"""Run existing converter APIs, publishing only complete, bounded Studio results."""

import json
import shutil

from .. import __version__, runner
from ..assessment import assess
from ..classification import summarize
from ..fingerprints import file_digest
from ..json_input import canonical_digest, read_json
from ..plan import make_plan
from ..recipe import save_recipe, write_json_new
from ..report_checks import check_report
from ..tuning import tune
from .bundle import artifacts
from .data import prepare
from .files import local, state, verify_file
from .health import diagnose
from .projects import source_digest
from .settings import checked, shape_args


def _relative_recipe(path, *, adapted=False):
    data = read_json(path)
    data["model"] = "adapted.onnx" if adapted else "model.onnx"
    if "dataset" in data:
        data["dataset"] = "data/calibration.txt"
    return data


def _relative_report(report, part, recipe):
    report["validation_manifest"] = "data/" + part + ".txt"
    report["candidate"]["recipe"] = recipe
    if "baseline" in report:
        report["baseline"]["recipe"] = "recipe.json"
    return report


def _rmse(config):
    return [f"{n}={limit}" for n, limit in config["rmse"].items()]


def _stats(report):
    run = report["candidate"]
    stats = {
        "samples": run["samples"],
        "rmse": {v["name"]: v["rmse"] for v in run["outputs"]},
        "tensor_sha256": report["validation_tensors_sha256"],
    }
    if report.get("classification"):
        measured = summarize(report["classification"], run["samples"], "baseline" in report)
        stats["classification"] = {k: measured[k] for k in ("top1", "new_errors", "correct", "output")}
    return stats


def _assess(recipe, path, dest, config, progress):
    progress("evaluate", "同次编译，对照 ONNX Runtime 与 Toolkit2 模拟器")
    report = assess(
        recipe,
        path / "validation.txt",
        export_artifacts=dest.parent / "artifacts",
        class_labels=path / "validation-labels.json" if config["labels"] else None,
    )
    report = _relative_report(report, "validation", "recipe.json")
    if config["labels"]:
        report["classification_gate"] = {
            "max_new_errors": config["max_new_errors"],
            "status": "rejected"
            if report["classification"]["new_errors"]["count"] > config["max_new_errors"]
            else "passed",
        }
    report_file = write_json_new(dest / "report.json", report)
    checks = check_report(
        report_file,
        max_rmse=_rmse(config),
        require_tensor_disjoint=True,
        max_new_errors=config["max_new_errors"] if config["labels"] else None,
    )
    write_json_new(dest / "checks.json", checks)
    source = dest.parent / "artifacts"
    if config["labels"]:
        verify_file(source / "candidate-top2.csv", report["candidate"]["top2"]["sha256"]).replace(
            dest / "candidate-top2.csv"
        )
    verdict = "measured"
    if not checks["passed"]:
        verdict = "rejected"
    else:
        verify_file(source / "candidate.rknn", report["candidate"]["artifact_sha256"]).replace(
            dest / "candidate.rknn"
        )
        if config["rmse"] or config["labels"]:
            verdict = "validation_only"
    shutil.rmtree(source)
    return {"verdict": verdict, "validation": _stats(report), "checks": checks["checks"]}


def _tune(recipe, path, dest, config, progress):
    progress("tune", f"搜索混合精度分支并独立复核，最多编译 {config['budget']} 次")
    experiment = dest.parent / "experiment"
    study = tune(
        recipe,
        path / "validation.txt",
        experiment,
        max_rmse=_rmse(config),
        holdout=path / "holdout.txt",
        groups=config["groups"],
        strategy="sensitivity" if config["strategy"] == "sensitivity_only" else config["strategy"],
        max_bytes=config["max_bytes"],
        max_fp16_groups=config["max_fp16"],
        budget=config["budget"],
        adapt_graph=config["adapt"],
        preprocess=path / "preprocess.json" if config["media"] else None,
        holdout_labels=path / "holdout-labels.json" if config["labels"] else None,
        max_new_errors=config["max_new_errors"] if config["labels"] else None,
    )
    decision = study["decision"]
    result = {
        "verdict": decision["status"],
        "decision": decision,
        "trials": len(study["trials"]),
        "group_names": [group["name"] for group in study["groups"]],
        "candidates": study["trials"],
        "attempts": len(study["trials"]) + int(bool(study["confirmation"])),
    }
    shutil.copyfile(experiment / "study.json", dest / "study.json")
    if "guidance" in study:
        from ..learning.guide import outcome
        result["guidance"] = outcome(study)
    patched = "patch_sha256" in study
    if patched:
        patch = experiment.with_name("experiment.adapt")
        for name in ("original.onnx", "adapted.onnx", "patch.json"):
            shutil.copyfile(patch / name, dest / name)
        result["patch"] = read_json(patch / "patch.json")
    accepted = decision["status"] == "confirmed"
    for part in ("validation", "holdout"):
        filename = part + ".json"
        if not (experiment / filename).is_file():
            continue
        report = read_json(experiment / filename)
        _relative_report(report, part, "recommended.json" if accepted else "not-exported")
        write_json_new(dest / filename, report)
        result[part] = _stats(report)
    if accepted:
        write_json_new(
            dest / "recommended.json", _relative_recipe(experiment / "recommended.json", adapted=patched)
        )
        model = verify_file(experiment / "recommended.rknn", study["artifact_sha256"])
        shutil.copyfile(model, dest / "candidate.rknn")
        stamp = experiment / "acceptance.json"
        if stamp.is_file():
            from ..deployment import accepted as verify_acceptance

            verify_acceptance(experiment)
            result["acceptance_sha256"] = file_digest(stamp)
    return result


def _compile(action, plan, samples, task, data, config, progress):
    dest, recipe = task / "exports", task / "execute.json"
    if action == "convert":
        progress("compile", "正在生成 RKNN 二进制")
        runner.convert(plan, samples, dest / "candidate.rknn")
        return {"verdict": "compiled"}
    if action == "layers":
        progress("layers", "正在获取真实 SDK 候选层")
        result = runner.list_layers(plan, samples)
        if not all(isinstance(name, str) and name.strip() for name in result["layers"]) or result.get(
            "precision"
        ) not in ("float16", "int16"):
            raise RuntimeError("SDK 返回的候选层格式无效。")
        write_json_new(dest / "layers.json", result)
        return {"verdict": "listed", "layers": result}
    if action == "evaluate":
        return _assess(recipe, data, dest, config, progress)
    if action == "tune":
        return _tune(recipe, data, dest, config, progress)
    raise ValueError("未知的 SDK 操作。")


def conversion_plan(model, folder, config):
    """Resolve the same conversion inputs during preflight and actual execution."""
    manifest = folder / "calibration.txt" if config["mode"] != "none" else None
    sdk = {
        key: config[key]
        for key in ("algorithm", "granularity", "dtype", "keep_layers", "quantize_layers")
    }
    for k in ("mean", "std"):
        if config[k] is not None:
            sdk[k] = json.dumps(config[k])
    plan, samples = make_plan(
        model, config["target"], shape_args(config), manifest, mode=config["mode"], **sdk
    )
    return plan, samples, manifest


def execute(project_root, task, progress):
    project, job = state(project_root), state(task, "job")
    action = job["action"]
    if action == "ingest" and job["project"] == project["id"]:
        from .fieldwork import execute as run_field

        return run_field(project_root, task, job, progress)
    if job["project"] != project["id"] or job["sources"] != source_digest(project):
        raise ValueError("输入清单在排队期间改变，请重新提交。")
    progress("inspect", "核对模型、尺寸和数据清单")
    model = verify_file(local(project_root, "model.onnx"), project["model_sha256"])
    config, ports = checked(project, action, job["config"])
    folder, dataset = prepare(project_root, project, config, ports, progress)
    progress("plan", "生成可重放的转换配方")
    plan, samples, manifest = conversion_plan(model, folder, config)
    dest = task / "exports"
    dest.mkdir()
    # Listing is a compiler query. Its downloadable recipe is the unmodified PTQ starting point.
    basis = plan
    if action == "layers":
        basis = {k: v for k, v in plan.items() if k not in ("hybrid_layers", "quantize_layers")}
        basis["quant_mode"] = "ptq"
        plan = dict(basis, quant_mode="hybrid")
    recipe = save_recipe(task / "execute.json", basis, manifest)
    write_json_new(dest / "recipe.json", _relative_recipe(recipe))
    public = dict(basis, model="model.onnx")
    write_json_new(dest / "plan.json", public)
    write_json_new(dest / "settings.json", config)
    result = {
        "schema_version": 1,
        "version": __version__,
        "action": action,
        "model_sha256": project["model_sha256"],
        "plan": public,
        "dataset": dataset,
        "verdict": "planned",
        "config_sha256": canonical_digest(config),
    }
    if action == "baseline":
        from . import baseline

        report = baseline.run(model, result, config, folder, progress)
        baseline.verify(report, project["model_sha256"], public, config, dataset["splits"]["validation"])
        write_json_new(dest / "baseline.json", report)
        result.update(verdict="baselined", baseline=report)
    elif action != "plan":
        progress("engine", "检查本机 Linux 容器和 SDK")
        environment = diagnose()
        status = environment["images"][plan["family"]]
        if not status["ready"]:
            if not environment["linux_engine"]:
                raise RuntimeError(environment["note"] + "已有项目和配方已保留，可以稍后重试。")
            raise RuntimeError(
                status["detail"] + f"。请执行 rknn-bridge doctor --prepare {plan['target']} 后重试。"
            )
        result["image_id"] = status["image_id"]
        with runner.managed_sdk(job["id"], plan["image"], status["image_id"]):
            result.update(_compile(action, plan, samples, task, folder, config, progress))
    progress("publish", "核对文件指纹")
    verify_file(model, project["model_sha256"])
    if dataset:
        from .data import checked_set

        checked_set(project_root, dataset["key"], dataset["sha256"])
    result["files"] = artifacts(dest)
    return result
