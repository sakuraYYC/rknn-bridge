"""Field holdouts can veto a deployment. They never enter ranking or calibration."""

import math
import os
from pathlib import Path
import re
from subprocess import CalledProcessError
import tempfile
import time

import numpy as np

from .assessment import assess, write_manifest
from .deployment import accepted, directory
from .fingerprints import DatasetFingerprints, dataset_signature, file_digest
from .json_input import canonical_digest, read_json
from .plan import read_dataset
from .preprocessing import prepare_one
from .recipe import read_recipe, save_recipe, write_json_new
from .report_checks import _output_errors
from .runner import worker_result
from .search import MAX_BUDGET, layer_names, next_groups, rank
from .study import _errors, _sha256, _uint, validate_limits
from .validation import _read_tensor, prepare_validation, tensor_keys

FEATURES = ("mean", "std", "min", "max", "mean_absolute_difference")


def features(values):
    x = np.asarray(values, dtype=np.float64).ravel()
    if not x.size or not np.isfinite(x).all():
        raise ValueError("现场样本含有无效值。")
    return np.array([x.mean(), x.std(), x.min(), x.max(), np.abs(np.diff(x)).mean() if x.size > 1 else 0])


def profile(calibration, field, threshold):
    """Descriptive distance only. A shifted sample is not proof of an accuracy loss."""
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("分布偏移阈值必须为正数。")
    baseline = np.array(calibration)
    mean, std = baseline.mean(axis=0), baseline.std(axis=0)
    floor = np.maximum(1, np.abs(mean)) * 1e-6
    shifted = []
    for i, row in enumerate(field, 1):
        distance = np.abs((row - mean) / np.maximum(std, floor))
        if distance.max() > threshold:
            shifted.append({"sample": i, "feature": FEATURES[int(distance.argmax())],
                            "z": float(distance.max())})
    return {"threshold": threshold, "features": list(FEATURES), "mean": mean.tolist(), "std": std.tolist(),
            "shifted": shifted}


def _old_splits(root, plan, study, calibration):
    seen = {x.hex() for x in tensor_keys(calibration, plan["inputs"], study["resize"])}
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("validation", "holdout"):
            manifest = Path(read_json(root / f"{name}.json")["validation_manifest"])
            if not manifest.is_absolute():
                # Windows extended paths do not collapse '..' during file access.
                manifest = Path(os.path.normpath(root / manifest))
            rows = read_dataset(manifest, len(plan["inputs"]))
            materialized = prepare_validation(plan, rows, tmp, study["resize"])
            if dataset_signature(DatasetFingerprints().rows(materialized)) != study["splits"][name]["sha256"]:
                raise ValueError("历史验证或留出数据已变更，无法证明批次独立。")
            seen.update(t.hex() for t in tensor_keys(materialized, plan["inputs"], False, prepared=True))
            if name == "validation":
                validation = rows
    return seen, validation, recover_trials(root, study, seen)


def recover_trials(root, study, seen=None):
    previous = []
    seen = set() if seen is None else seen
    for folder, doc in past_batches(root, study):
        if seen.intersection(doc["sample_hashes"]):
            raise ValueError("历史回灌样本与其他批次或原始数据重复。")
        seen.update(doc["sample_hashes"])
        path = folder / "continuation.json"
        if path.is_symlink():
            raise ValueError("续搜记录不允许使用符号链接。")
        if path.exists():
            history = read_json(path)
            validate_continuation(doc, history)
            if history["used"]:
                previous.append(history)
    return replay_frontiers(study, previous)


def past_batches(root, study):
    """Validate the whole batch before it can authorize shipment or inform another search."""
    parent = root / "field-batches"
    recipe = root / "recommended.json"
    if parent.is_symlink() or recipe.is_symlink():
        raise ValueError("历史批次不允许使用符号链接。")
    recipe_hash = file_digest(recipe)
    for folder in sorted(parent.glob("*")):
        if folder.is_symlink():
            raise ValueError("历史批次不允许使用符号链接。")
        if not folder.name.startswith("B-") and not (folder / "batch.json").is_file():
            continue
        metadata, report = folder / "batch.json", folder / "report.json"
        if metadata.is_symlink() or report.is_symlink() or not metadata.is_file() or not report.is_file():
            raise ValueError("历史回灌批次不完整或含有符号链接。")
        batch = validate_batch(read_json(metadata), read_json(report), study=study)
        if (batch["batch"] != folder.name or batch["report_sha256"] != file_digest(report)
                or batch["recipe_sha256"] != recipe_hash):
            raise ValueError("历史批次与评估报告或冻结配方不一致。")
        yield folder, batch


def validate_batch(batch, report, *, study=None):
    """Recompute the case identity and gate from the bounded copies used by the library."""
    from .classification import summarize

    hashes = batch["sample_hashes"]
    if not isinstance(hashes, list) or not hashes or not all(_sha256(v) for v in hashes):
        raise ValueError("历史批次缺少有效的张量指纹。")
    expected = "B-" + canonical_digest([batch["artifact_sha256"], hashes])[:16]
    run = report["candidate"]
    if (batch["kind"] != "ingest" or batch["schema_version"] != 1 or batch["batch"] != expected
            or report["validation_manifest"] != expected or batch["model_sha256"] != report["model_sha256"]
            or run["calibration_content_sha256"] != batch["calibration_sha256"]
            or run["validation_rows_matching_calibration_tensors"] != 0 or len(hashes) != len(set(hashes))
            or run["samples"] != len(hashes) or not isinstance(batch["new_samples"], list)
            or not all(type(i) is int and i == n for n, i in enumerate(batch["new_samples"], 1))
            or len(batch["new_samples"]) != len(hashes)
            or len(batch["transforms"]) != len(hashes) or batch["replay_builds"] != 1):
        raise ValueError("回灌批次编号、样本或冻结输入有误。")
    shift = batch["distribution"]
    threshold = shift["threshold"]
    if (shift["features"] != list(FEATURES) or type(threshold) not in (float, int)
            or not 0 < threshold < math.inf or not isinstance(shift["shifted"], list)):
        raise ValueError("现场偏移统计或阈值无效。")
    last = 0
    for row in shift["shifted"]:
        if (not _uint(row["sample"], last + 1, len(hashes)) or row["feature"] not in FEATURES
                or type(row["z"]) not in (float, int) or not threshold < row["z"] < math.inf):
            raise ValueError("偏移样本的编号或偏移量不匹配。")
        last = row["sample"]
    limits = batch["limits"]
    cap = batch.get("max_new_errors", 0)
    needs_labels = batch.get("requires_labels", False)
    if study and (limits != study["limits"] or cap != study.get("max_new_errors", 0)
                  or needs_labels != ("classification" in study["confirmation"])
                  or batch["artifact_sha256"] != study["artifact_sha256"]
                  or study["model_sha256"] != batch["model_sha256"]
                  or study["splits"]["calibration"]["sha256"] != batch["calibration_sha256"]):
        raise ValueError("现场批次的模型、校准或验收条件与原实验不符。")
    rmse = _output_errors(run)
    validate_limits(limits, rmse)
    if type(cap) is not int or cap < 0 or type(needs_labels) is not bool:
        raise ValueError("回灌批次的判定指标无效。")
    reasons = [k for k, limit in limits["rmse"].items() if rmse[k] > limit]
    errors = None
    if "classification" in report:
        errors = summarize(report["classification"], len(hashes), False)["new_errors"]
        if errors["count"] > cap:
            reasons.append("max_new_errors")
    elif needs_labels:
        reasons.append("missing_labels")
    if (batch["new_errors"] != errors or rmse != batch["rmse"] or reasons != batch["reasons"]
            or batch["passed"] is not (not reasons)):
        raise ValueError("回灌批次的测量与验收结论不一致。")
    return batch


def next_frontier(study, trials):
    """Expand adjacent untried groups of a nondominated parent first."""
    view = rank(trials, study["limits"])
    seen = {tuple(t["groups"]) for t in trials}
    cap = study["limits"].get("fp16_groups")
    order = sorted((t for t in trials if t["id"] in view["frontier"]),
                   key=lambda t: (t["id"] != view["selected"], -len(t["groups"]), t["id"]))
    for parent in order:
        ids = parent["groups"]
        if cap is not None and len(ids) >= cap:
            continue
        for i in range(len(study["groups"])):
            child = tuple(sorted([*ids, i]))
            if i not in ids and child not in seen:
                return list(child), parent["id"]
    option = next_groups(len(study["groups"]), trials, study["limits"], study["strategy"])
    return option, None


def validate_continuation(batch, history):
    if (batch["passed"] or history.get("status") != "needs_new_holdout"
            or not _uint(history.get("budget"), 0, MAX_BUDGET)
            or not _uint(history.get("used"), 0, history["budget"])
            or not isinstance(history.get("trials"), list) or history["used"] != len(history["trials"])
            or not _sha256(history.get("validation_sha256"))
            or history.get("batch", batch["batch"]) != batch["batch"]):
        raise ValueError("续搜预算或复核状态不一致。")
    for key in ("prior_frontier", "frontier"):
        ids = history.get(key)
        if (not isinstance(ids, list) or not ids
                or any(not isinstance(t, str) or not re.fullmatch(r"T[0-9]{2,}", t) for t in ids)
                or len(ids) != len(set(ids))):
            raise ValueError("续搜的 Pareto 前沿编号无效。")


def replay_frontiers(study, previous):
    """Recover the deterministic expansion order. Do not rank holdout or field metrics."""
    trials = list(study["trials"])
    try:
        ordered = sorted(previous, key=lambda h: int(h["trials"][0]["id"][1:]))
        for entry in ordered:
            if (entry["validation_sha256"] != study["splits"]["validation"]["sha256"]
                    or entry["prior_frontier"] != rank(trials, study["limits"])["frontier"]
                    or ("prior_sha256" in entry and entry["prior_sha256"] != canonical_digest(trials))):
                raise ValueError("续搜记录的验证集或前沿与已有实验不一致。")
            for row in entry["trials"]:
                indices, parent = next_frontier(study, trials)
                if (indices is None or row["id"] != f"T{len(trials):02d}" or row["parent"] != parent
                        or canonical_digest(row["groups"]) != canonical_digest(indices)
                        or not _uint(row["elapsed_ms"])):
                    raise ValueError("历史续搜存在重复组合、跳号或前沿来源不匹配。")
                if "error" in row:
                    if (row["error"] not in ("ValueError", "RuntimeError", "CalledProcessError", "GraphImportError")
                            or "bytes" in row or "rmse" in row):
                        raise ValueError("历史续搜的失败记录不完整。")
                else:
                    _errors(row["rmse"], trials[0]["rmse"])
                    if not _uint(row["bytes"], 1):
                        raise ValueError("历史续搜的模型大小无效。")
                trials.append(row)
            if entry["frontier"] != rank(trials, study["limits"])["frontier"]:
                raise ValueError("续搜后的 Pareto 前沿与复算结果不一致。")
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError("历史续搜记录不完整。") from exc
    return trials


def resume(study, plan, calibration, dataset, validation, budget, output, *, prior):
    """No field manifest or sample path is passed to this routine or its SDK process."""
    trials = list(prior)
    plan = dict(plan, quant_mode="ptq")
    plan.pop("hybrid_layers", None)
    plan.pop("quantize_layers", None)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        tensors = prepare_validation(plan, validation, folder, study["resize"])
        if dataset_signature(DatasetFingerprints().rows(tensors)) != study["splits"]["validation"]["sha256"]:
            raise ValueError("续搜只能复用冻结的选优验证集。")
        write_manifest(folder, tensors)
        for _ in range(budget):
            indices, parent = next_frontier(study, trials)
            if indices is None:
                break
            variant = dict(plan, quant_mode="hybrid", hybrid_layers=layer_names(study["groups"], indices))
            ident = f"T{len(trials):02d}"
            row = {"id": ident, "groups": indices, "parent": parent}
            save_recipe(output / f"{ident}.json", variant, dataset)
            start = time.perf_counter()
            try:
                with worker_result(dict(variant, operation="trial"), calibration, None, "trial.json",
                                   validation_dir=folder) as path:
                    metrics = read_json(path)
                    if metrics["samples"] != len(validation):
                        raise ValueError("续搜样本数不匹配。")
                    values = _output_errors(metrics)
                    _errors(values, trials[0]["rmse"])
                    row.update(bytes=path.with_suffix(".rknn").stat().st_size, rmse=values)
            except (ValueError, RuntimeError, CalledProcessError) as exc:
                row["error"] = type(exc).__name__
            row["elapsed_ms"] = round(1000 * (time.perf_counter() - start))
            trials.append(row)
    ranked = rank(trials, study["limits"])
    return {"budget": budget, "used": len(trials) - len(prior), "batch": output.name,
            "prior_sha256": canonical_digest(prior), "prior_frontier": rank(prior, study["limits"])["frontier"],
            "trials": trials[len(prior):], "frontier": ranked["frontier"], "status": "needs_new_holdout",
            "validation_sha256": study["splits"]["validation"]["sha256"]}


def ingest(root, sources, *, labels=None, threshold=3.0, budget=2):
    from .board import board_blocked
    root = Path(root).resolve()
    if board_blocked(root):
        raise ValueError("板端复核未通过，请先更正并独立验收。")
    study, compiler = accepted(root)
    if type(budget) is not int or not 0 <= budget <= MAX_BUDGET:
        raise ValueError("额外编译预算超出范围。")
    recipe = root / "recommended.json"
    plan, calibration, dataset = read_recipe(recipe, include_dataset=True)
    expected = study["splits"]["calibration"]["sha256"]
    if file_digest(plan["model"]) != study["model_sha256"] or dataset_signature(
            DatasetFingerprints().rows(calibration)) != expected:
        raise ValueError("冻结模型或校准数据发生变化，禁止回灌。")
    if len(plan["inputs"]) != 1 or not sources:
        raise ValueError("现场回灌目前支持单输入图像、录音或张量批次。")
    seen, validation, prior = _old_splits(root, plan, study, calibration)
    paths = [Path(p).resolve(strict=True) for p in sources]
    media, port = compiler.get("media"), plan["inputs"][0]
    baseline = [features(_read_tensor(row[0], port, study["resize"])) for row in calibration]
    with tempfile.TemporaryDirectory() as tmp:
        prepared, hashes, values, transforms = [], [], [], []
        for i, path in enumerate(paths, 1):
            dest = Path(tmp) / f"{i:06d}.npy"
            transforms.append(prepare_one(path, dest, port, media, study["resize"]))
            key = tensor_keys([[dest]], [port], False, prepared=True)[0].hex()
            if key in seen:
                raise ValueError(f"第 {i} 个样本与历史数据或本批数据重复，拒绝作为新留出集。")
            seen.add(key)
            hashes.append(key)
            values.append(features(np.load(dest, allow_pickle=False)))
            prepared.append(dest)
        identity = canonical_digest([study["artifact_sha256"], hashes])
        batch_id = "B-" + identity[:16]
        folder = root / "field-batches" / batch_id
        distribution = profile(baseline, values, threshold)
        manifest = Path(tmp) / "field.txt"
        manifest.write_text("".join(p.name + "\n" for p in prepared), encoding="utf-8")
        mapped = None
        if labels:
            data = read_json(labels)
            if (len(set(p.name for p in paths)) != len(paths)
                    or set(data["labels"]) != {p.name for p in paths}):
                raise ValueError("现场分类标签须按无重复的媒体文件名提供。")
            mapped = write_json_new(Path(tmp) / "labels.json", dict(data, labels={
                value.name: data["labels"][src.name] for value, src in zip(prepared, paths, strict=True)}))
        report = assess(recipe, manifest, class_labels=mapped)
        if report["candidate"]["calibration_content_sha256"] != expected or file_digest(plan["model"]) != study["model_sha256"]:
            raise ValueError("回灌期间校准数据或原图发生变化。")
        if report["candidate"]["validation_rows_matching_calibration_tensors"] != 0:
            raise ValueError("现场批次的独立性无法确认。")
        rmse = {v["name"]: v["rmse"] for v in report["candidate"]["outputs"]}
        reasons = [k for k, limit in study["limits"]["rmse"].items() if rmse[k] > limit]
        if "classification" in study["confirmation"] and not mapped:
            reasons.append("missing_labels")
        errors = report.get("classification", {}).get("new_errors")
        if errors and errors["count"] > study.get("max_new_errors", 0):
            reasons.append("max_new_errors")
        batch = {"schema_version": 1, "kind": "ingest", "batch": batch_id,
                 "requires_labels": "classification" in study["confirmation"],
                 "max_new_errors": study.get("max_new_errors", 0),
                 "model_sha256": study["model_sha256"], "artifact_sha256": study["artifact_sha256"],
                 "calibration_sha256": expected, "recipe_sha256": file_digest(recipe),
                 "backend": report["backend"], "replay_builds": 1, "sample_hashes": hashes,
                 "new_samples": list(range(1, len(prepared) + 1)), "distribution": distribution,
                 "transforms": transforms, "rmse": rmse, "new_errors": errors, "limits": study["limits"],
                 "passed": not reasons, "reasons": reasons}
        with directory(folder) as stage:
            report["validation_manifest"] = batch_id
            report["candidate"]["recipe"] = "recommended.json"
            write_json_new(stage / "report.json", report)
            batch["report_sha256"] = file_digest(stage / "report.json")
            validate_batch(batch, report, study=study)
            write_json_new(stage / "batch.json", batch)
    if reasons:
        if not (root / "field-block.json").exists():
            write_json_new(root / "field-block.json", {"batch": batch_id, "reasons": reasons})
        if reasons != ["missing_labels"]:
            history = resume(study, plan, calibration, dataset, validation, budget, folder, prior=prior)
            write_json_new(folder / "continuation.json", history)
    return folder / "batch.json"
