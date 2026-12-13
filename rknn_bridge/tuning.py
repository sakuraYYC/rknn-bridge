"""Host orchestration for a reproducible search followed by a single independent retest."""

import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .assessment import describe_run, evaluation_report, manifest_label, write_manifest
from .dataset import _publish
from .fingerprints import DatasetFingerprints, dataset_signature, file_digest
from .plan import read_dataset
from .quantization import available_modes
from .recipe import read_recipe, save_recipe, write_json_new
from .report_checks import _output_errors, parse_limits
from .runner import GraphImportError, worker_result
from .search import MAX_BUDGET, MAX_GROUPS, STRATEGIES, layer_names, rank
from .study import KIND, decide, validate_limits, validate_study
from .validation import prepare_validation, tensor_keys


@dataclass
class _Split:
    manifest: Path
    rows: list
    tensors: list
    digest: str

    @classmethod
    def prepare(cls, plan, manifest, folder, resize):
        manifest = Path(manifest).resolve()
        rows = read_dataset(manifest, len(plan["inputs"]))
        tensors = prepare_validation(plan, rows, folder, resize=resize)
        digest = dataset_signature(DatasetFingerprints().rows(tensors))
        return cls(manifest, rows, tensors, digest)


def _check_splits(plan, calibration, splits, resize):
    seen = set(tensor_keys(calibration, plan["inputs"], resize))
    calibration_keys = seen.copy()
    fingerprints = None
    for name, split in splits.items():
        keys = set(tensor_keys(split.tensors, plan["inputs"], resize, prepared=True))
        if seen.intersection(keys):
            raise ValueError(f"{name} 与前面的数据集存在相同输入张量，请重新划分样本。")
        if len(keys) != len(split.rows):
            raise ValueError(f"{name} 存在重复的输入张量，请去重后再运行。")
        seen.update(keys)
        if name == "validation" and len(calibration_keys) + len(keys) <= 8192:
            # Capture calibration and validation only. Never include deployment
            # holdout samples, even as hashes, in the learning corpus.
            fingerprints = sorted(key.hex() for key in calibration_keys | keys)
    return fingerprints


def _artifact(report_path, destination, expected=None):
    artifact = report_path.with_suffix(".rknn")
    if (artifact.is_symlink() or not artifact.is_file() or not artifact.stat().st_size
            or expected is not None and artifact.stat().st_size != expected):
        raise RuntimeError("SDK 导出的模型文件缺失或大小不符。")
    shutil.copyfile(artifact, destination)


def _run_metrics(recipe, plan, metrics, split, cal_keys):
    run = describe_run(recipe, plan, metrics, split.rows, split.manifest, cal_keys, 0)
    run["validation_rows_matching_calibration_tensors"] = 0  # _check_splits ran before search.
    return run, _output_errors(run)


def _save_trials(raw, study, selection, plan, dataset, cal_keys, staging, output):
    plans, runs = {}, {}
    for trial in raw["trials"]:
        ident = trial["id"]
        layers = layer_names(study["groups"], trial["groups"])
        variant = dict(plan, quant_mode="hybrid", hybrid_layers=layers) if layers else plan
        plans[ident] = variant
        name = f"{ident}.json"
        save_recipe(staging / name, variant, dataset)
        if "error" not in trial:
            run, errors = _run_metrics(output / name, variant, trial.pop("metrics"), selection, cal_keys)
            if errors != trial["rmse"]:
                raise RuntimeError("SDK 报告与试验的逐输出误差不一致。")
            runs[ident] = run
        study["trials"].append(trial)
    choice = rank(study["trials"], study["limits"])
    if choice["selected"] != raw["selected"]:
        raise RuntimeError("宿主机与 SDK 的选优结果不一致。")
    pick = choice["selected"] or choice["closest"]
    return plans[pick], runs[pick], runs["T00"], choice["selected"]


def _portable_report(report, directory):
    """Use paths relative to an experiment before sealing it for device handoff."""
    report["validation_manifest"] = manifest_label(report["validation_manifest"], directory)
    for key in ("candidate", "baseline"):
        if key in report:
            report[key]["recipe"] = manifest_label(report[key]["recipe"], directory)
    return report


def _experiment(plan, calibration, dataset, splits, root, spec, study, cal_keys, staging, output,
                labels=None, priority=None):
    validation = splits["validation"]
    folder = root / "selection"
    write_manifest(folder, validation.tensors)
    model = staging / "recommended.rknn"
    # Only the selection split is mounted here. The search cannot read holdout tensors.
    request = dict(plan, operation="tune", search=spec)
    if priority is not None:
        from .learning import guide
        if guide.activated(plan, spec, priority):
            request["_priority"] = priority
    with worker_result(request, calibration, None, "study.json", validation_dir=folder) as path:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if priority is not None:
            study["guidance"] = guide.finish(priority, raw) if "_priority" in request else {
                "status": "fallback", "reason": "unsupported" if spec["strategy"] != "sensitivity" or
                plan["target"] != "rk3588" or plan["version"] != "2.5.0" else "no_choice"}
        study["groups"] = raw["groups"]
        chosen, candidate, baseline, selected = _save_trials(
            raw, study, validation, plan, dataset, cal_keys, staging, output)
        if selected and not spec["confirm"]:
            winner = next(row for row in study["trials"] if row["id"] == selected)
            _artifact(path, model, winner["bytes"])

    if selected and spec["confirm"]:
        # Freeze the recipe, then rebuild it in a fresh SDK process. Re-evaluate
        # both splits on that same build. A failed retest never triggers reselection.
        holdout = splits["holdout"]
        write_manifest(root, validation.tensors)
        write_manifest(root, holdout.tensors, "holdout")
        final = dict(chosen, operation="trial", holdout_dataset="/validation/holdout.txt",
                     compiler_ports=True)
        if labels:
            final["class_output"] = labels[0]
        with worker_result(final, calibration, None, "recheck.json", validation_dir=root) as path:
            metrics = json.loads(path.read_text(encoding="utf-8"))
            _artifact(path, model)
        ports = metrics.pop("compiler_ports", None)
        chosen["source_layouts"] = metrics.pop("source_layouts", {})
        recipe = output / f"{selected}.json"
        result, unseen = _run_metrics(recipe, chosen, metrics.pop("holdout"), holdout, cal_keys)
        metrics.pop("predictions", None)
        candidate, retested = _run_metrics(recipe, chosen, metrics, validation, cal_keys)
        study["confirmation"] = {"id": selected, "bytes": model.stat().st_size,
                                 "validation": retested, "holdout": unseen}
        report = evaluation_report(study["model_sha256"], holdout.manifest, holdout.digest, study["resize"], result)
        if labels:
            from .classification import attach
            attach(report, labels[0], labels[1])
            raw = report["classification"]
            study["confirmation"]["classification"] = {
                k: raw[k] for k in ("output", "classes", "truth", "reference", "candidate")}
            allowed = study["max_new_errors"]
            report["classification_gate"] = {
                "max_new_errors": allowed, "status": "rejected" if raw["new_errors"]["count"] > allowed else "passed"}
        write_json_new(staging / "holdout.json", _portable_report(report, output))
    report = evaluation_report(study["model_sha256"], validation.manifest, validation.digest,
                               study["resize"], candidate, baseline)
    write_json_new(staging / "validation.json", _portable_report(report, output))
    study = validate_study(study)
    study["decision"] = decide(study)
    if study["decision"]["recommended"]:
        save_recipe(staging / "recommended.json", chosen, dataset)
        study["artifact_sha256"] = file_digest(model)
    else:
        model.unlink(missing_ok=True)
    write_json_new(staging / "study.json", study)
    if "partition" in chosen:
        from .partition import record
        record(staging, chosen, study)
    if study["decision"]["status"] == "confirmed" and ports:
        from .deployment import freeze
        freeze(staging, chosen, study, ports)
    return study


def tune(recipe, validation, output, *, max_rmse, groups=(), budget=8, max_bytes=None,
         max_fp16_groups=None, holdout=None, resize=False, strategy="sensitivity",
         holdout_labels=None, max_new_errors=None, adapt_graph=False, preprocess=None,
         learning_store=None, learning_pool=None):
    output = Path(output).absolute()
    if os.path.lexists(output):
        raise FileExistsError(f"输出目录已存在，请指定新目录：{output}")
    plan, calibration, dataset = read_recipe(recipe, include_dataset=True)
    if adapt_graph or (plan["family"] == "toolkit2" and any(
            n["reason"] == "cpu_fallback" for n in plan.get("preflight", []))):
        from .graph_patch import adapt
        patched = output.with_name(output.name + ".adapt")
        adapt(recipe, validation, patched, resize=resize,
              trigger="requested" if adapt_graph else "cpu_fallback")
        recipe = patched / "adapted.json"
        plan, calibration, dataset = read_recipe(recipe, include_dataset=True)
    if preprocess:
        from .preprocessing import check_prepared, validate_media
        from .json_input import read_json
        if len(plan["inputs"]) != 1:
            raise ValueError("媒体前处理合同当前只支持单输入模型。")
        plan["media"] = validate_media(read_json(preprocess), plan["inputs"][0])
        check_prepared(plan["media"], calibration)
        for split in (validation, holdout):
            if split is not None:
                check_prepared(plan["media"], read_dataset(Path(split).resolve(), 1))
        if plan["media"].get("scale", 1) != 1 and "std_values" in plan:
            raise ValueError("合同缩放与 SDK std 同时启用，可能重复归一化。")
    labels = None
    if holdout_labels is not None:
        from .classification import read_labels
        if not holdout:
            raise ValueError("留出标签需要独立的 --holdout 清单。")
        labels = read_labels(holdout_labels, holdout, plan)
        if max_new_errors is None:
            max_new_errors = 0
    if max_new_errors is not None and (not labels or type(max_new_errors) is not int or max_new_errors < 0):
        raise ValueError("--max-new-errors 需要非负整数和 --holdout-labels。")
    if (plan["family"] != "toolkit2" or "hybrid" not in available_modes(plan["target"])
            or plan["quant_mode"] != "ptq"):
        raise ValueError("tune 需要支持混合量化的 Toolkit2 芯片和一份带校准集的 PTQ 配方。")
    minimum = 2 + int(holdout is not None)
    if type(budget) is not int or not minimum <= budget <= MAX_BUDGET:
        raise ValueError(f"编译预算须为 {minimum} 到 {MAX_BUDGET}，含 PTQ 基线和可选复核。")
    if strategy not in STRATEGIES:
        raise ValueError("搜索策略需要 sensitivity 或 greedy。")
    if len(groups) > MAX_GROUPS or any(not isinstance(s, str) or not s.strip() for s in groups):
        raise ValueError(f"请指定最多 {MAX_GROUPS} 组非空候选层名或前缀。")
    outputs = {v["name"]: v for v in plan["outputs"]}
    limits = {"rmse": parse_limits(max_rmse, outputs), "bytes": max_bytes, "fp16_groups": max_fp16_groups}
    validate_limits(limits, outputs)
    spec = {"groups": list(groups), "limits": limits, "attempts": budget - int(holdout is not None),
            "confirm": holdout is not None, "strategy": strategy}
    model_hash = file_digest(plan["model"])
    cal_keys = DatasetFingerprints().rows(calibration)
    study = {"kind": KIND, "schema_version": 1, "target": plan["target"], "sdk_version": plan["version"],
             "model_sha256": model_hash, "budget": budget, "resize": resize, "strategy": strategy,
             "limits": limits, "trials": [],
             "splits": {"calibration": {"rows": len(cal_keys), "sha256": dataset_signature(cal_keys)}}}
    output.parent.mkdir(parents=True, exist_ok=True)
    if labels:
        study["max_new_errors"] = max_new_errors
    with tempfile.TemporaryDirectory(prefix="tune-") as scratch:
        root = Path(scratch)
        splits = {"validation": _Split.prepare(plan, validation, root / "selection", resize)}
        if holdout is not None:
            splits["holdout"] = _Split.prepare(plan, holdout, root / "unseen", resize)
        fingerprints = _check_splits(plan, calibration, splits, resize)
        if fingerprints:
            study["learning_inputs"] = fingerprints
        if "patch_sha256" in plan:
            from .graph_patch import check_patch
            check_patch(plan, tensors=splits["validation"].tensors)
            study["patch_sha256"] = plan["patch_sha256"]
        for name, split in splits.items():
            study["splits"][name] = {"rows": len(split.rows), "sha256": split.digest}
        with tempfile.TemporaryDirectory(dir=output.parent, prefix=".rknn-tune-") as directory:
            staging = Path(directory)
            if "patch_sha256" in plan:
                shutil.copyfile(Path(plan["model"]).with_name("patch.json"), staging / "patch.json")
                if file_digest(staging / "patch.json") != study["patch_sha256"]:
                    raise ValueError("补丁在准备搜索期间发生变化。")
            try:
                from .learning.guide import listen
                # In Studio the parent process owns the local engine, even if this worker is stopped.
                supervised = os.environ.get("RKNN_STUDIO_PRIORITY") if os.environ.get("RKNN_STUDIO_SUPERVISED") else None
                with listen(None if supervised else learning_store, root, learning_pool) as priority:
                    study = _experiment(plan, calibration, dataset, splits, root, spec, study, cal_keys,
                                        staging, output, labels, Path(supervised) if supervised else priority)
            except GraphImportError:
                if not plan.get("preflight") or "patch_sha256" in plan or "partition" in plan:
                    raise
                from .graph_patch import adapt
                patched = output.with_name(output.name + ".adapt")
                adapt(recipe, validation, patched, resize=resize, trigger="sdk_import_failed")
                return tune(patched / "adapted.json", validation, output, max_rmse=max_rmse,
                            groups=groups, budget=budget, max_bytes=max_bytes, max_fp16_groups=max_fp16_groups,
                            holdout=holdout, resize=resize, strategy=strategy, holdout_labels=holdout_labels,
                            max_new_errors=max_new_errors, preprocess=preprocess, learning_store=learning_store,
                            learning_pool=learning_pool)
            if "patch_sha256" in plan and file_digest(Path(plan["model"]).with_name("patch.json")) != plan["patch_sha256"]:
                raise ValueError("补丁在实验期间发生变化，已取消发布结果。")
            if (file_digest(plan["model"]) != model_hash or
                    DatasetFingerprints().rows(read_dataset(dataset, len(plan["inputs"]))) != cal_keys):
                raise ValueError("实验期间模型或校准数据发生变化，已取消发布结果。")
            _publish(staging, output)
    return study
