"""Compare compiler configurations on the same raw validation tensors."""

import json
import os
import shutil
import tempfile
from pathlib import Path

from .fingerprints import DatasetFingerprints, dataset_signature, file_digest
from .plan import read_dataset
from .recipe import read_recipe
from .runner import worker_result
from .validation import prepare_validation, tensor_keys


def manifest_label(path, parent):
    try:
        return Path(os.path.relpath(path, parent)).as_posix()
    except ValueError:  # A Windows path can live on a different drive.
        return str(path)


def _normalization(plan, key, default):
    rows = plan.get(key) or [[default]] * len(plan["inputs"])
    # A repeated constant (including an explicitly configured SDK default)
    # has the same effect on each channel as a one-element row.
    return [row[:1] if all(value == row[0] for value in row) else row for row in rows]


def _run(recipe, plan, calibration, folder, rows, manifest, fingerprints, validation_keys,
         validation_tensors, resize, *, artifact=None):
    calibration_keys = fingerprints.rows(calibration)
    calibrated = set(calibration_keys)
    # An SDK can accept calibration formats the host cannot decode (e.g.
    # images of another size). Preserve the byte check and report that the
    # stronger comparison is unavailable. Never count this as zero matches.
    try:
        prepared = set(tensor_keys(calibration, plan["inputs"], resize))
        overlap = sum(key in prepared for key in validation_tensors)
    except ValueError:
        overlap = None
    job = dict(plan, operation="evaluate")
    if artifact is not None:
        job.update(operation="trial", compiler_ports=True)
        if job.get("class_output"):
            job["export_top2"] = True
    with worker_result(job, calibration, None, "report.json",
                       validation_dir=folder) as path:
        metrics = json.loads(path.read_text(encoding="utf-8"))
        if artifact is not None:
            exported = path.with_suffix(".rknn")
            if not exported.is_file() or not exported.stat().st_size or not metrics.get("compiler_ports"):
                raise ValueError("评估编译未生成配套的二进制文件和端口记录。")
            shutil.copyfile(exported, artifact)
            metrics["artifact_sha256"] = file_digest(artifact)
            if job.get("export_top2"):
                from .rankings import export_top2
                predictions = metrics["predictions"]
                metrics["top2"] = export_top2(artifact.with_name(artifact.stem + "-top2.csv"),
                                             metrics.get("top2"), predictions["observed"], predictions["classes"])
    run = describe_run(recipe, plan, metrics, rows, manifest, calibration_keys,
                       sum(key in calibrated for key in validation_keys))
    run["validation_rows_matching_calibration_tensors"] = overlap
    return run


def describe_run(recipe, plan, metrics, rows, manifest, calibration_keys, overlap):
    expected = [output["name"] for output in plan["outputs"]]
    if (type(metrics.get("samples")) is not int or metrics["samples"] != len(rows)
            or [o["name"] for o in metrics["outputs"]] != expected):
        raise ValueError("模拟器的输出清单或样本数与评估计划不符。")
    for output in metrics["outputs"]:
        index = output["worst_sample"]
        if type(index) is not int or not 1 <= index <= len(rows):
            raise ValueError("模拟器报告返回了无效的验证样本编号。")
        output["worst_sample_inputs"] = [manifest_label(p, manifest.parent) for p in rows[index - 1]]
    settings = ("target", "family", "version", "quant_mode", "quantized_dtype", "quantized_algorithm",
                "quantized_method", "mean_values", "std_values", "hybrid_layers", "quantize_layers")
    return {
        "recipe": str(Path(recipe).resolve()),
        "settings": {k: plan[k] for k in settings if k in plan},
        "calibration_rows": len(calibration_keys),
        "calibration_content_sha256": dataset_signature(calibration_keys),
        "validation_rows_matching_calibration_content": overlap,
        **metrics,
    }


def write_manifest(folder, tensors, name="validation"):
    with (folder / f"{name}.txt").open("w", encoding="ascii", newline="\n") as stream:
        for group in tensors:
            paths = ["/validation/" + p.relative_to(folder).as_posix() for p in group]
            stream.write(" ".join(paths) + "\n")


def evaluation_report(model_hash, manifest, tensor_hash, resize, candidate, baseline=None):
    report = {
        "schema_version": 1, "reference": "ONNX Runtime CPU", "backend": "RKNN-Toolkit2 PC simulator",
        "model_sha256": model_hash, "validation_manifest": str(manifest),
        "validation_tensors_sha256": tensor_hash,
        "image_resize": "bilinear_stretch" if resize else "exact",
        "candidate": candidate,
    }
    if baseline is not None:
        report["baseline"] = baseline
        report["candidate_minus_baseline"] = [
            {"name": actual["name"], "mae_delta": actual["mae"] - prior["mae"],
             "rmse_delta": actual["rmse"] - prior["rmse"]}
            for actual, prior in zip(candidate["outputs"], baseline["outputs"], strict=True)
        ]
    return report


def assess(recipe, validation, *, against=None, resize=False, class_labels=None, original_model=None,
           export_artifacts=None):
    kwargs = dict(against=against, resize=resize, class_labels=class_labels, original_model=original_model)
    if export_artifacts is None:
        return _assess(recipe, validation, None, **kwargs)
    from .deployment import directory
    with directory(export_artifacts) as folder:
        return _assess(recipe, validation, folder, **kwargs)


def _assess(recipe, validation, exports, *, against, resize, class_labels, original_model):
    plan, calibration = read_recipe(recipe)
    if plan["family"] != "toolkit2":
        raise ValueError("PC 模拟器评估需要 Toolkit2；Toolkit 1.7.5 的模型需在目标设备上验证。")
    model_hash = file_digest(plan["model"])
    if against is not None:
        alternate, alt_calibration = read_recipe(against)
        if plan["model"] != alternate["model"] and model_hash != file_digest(alternate["model"]):
            raise ValueError("两套配置必须使用相同的 ONNX 模型内容。")
        for key in ("target", "inputs"):
            if plan[key] != alternate[key]:
                raise ValueError(f"两套配置的 {key} 不同，请用同一芯片、输入尺寸及预处理比较量化误差。")
        for key, default in (("mean_values", 0), ("std_values", 1)):
            if _normalization(plan, key, default) != _normalization(alternate, key, default):
                raise ValueError(f"两套配置的 {key} 不同，请在相同预处理下比较误差。")

    manifest = Path(validation).resolve()
    rows = read_dataset(manifest, len(plan["inputs"]))
    if class_labels is not None:
        from .classification import attach, read_labels
        name, labels = read_labels(class_labels, manifest, plan)
        plan["class_output"] = name
        if against is not None:
            alternate["class_output"] = name
    fingerprints = DatasetFingerprints()
    validation_keys = fingerprints.rows(rows)
    with tempfile.TemporaryDirectory(prefix="rknn-eval-") as scratch:
        folder = Path(scratch)
        tensors = prepare_validation(plan, rows, folder, resize=resize)
        write_manifest(folder, tensors)
        tensor_hash = dataset_signature(fingerprints.rows(tensors))
        if original_model is not None:
            import onnx
            from .equalize import MAX_FLOAT_DRIFT, verify_outputs
            from .inspect_model import inspect_model
            original_model = Path(original_model).resolve()
            original_hash = file_digest(original_model)
            if against is not None or inspect_model(original_model)["external_data"]:
                raise ValueError("跨图拆分需使用内置权重的原始模型，并与 --against 分开运行。")
            proof = verify_outputs(onnx.load(original_model), onnx.load(plan["model"]), plan["inputs"],
                                   tensors, plan=plan)
            plan["original_model"] = str(original_model)
        validation_tensors = tensor_keys(tensors, plan["inputs"], resize, prepared=True)
        context = (folder, rows, manifest, fingerprints, validation_keys, validation_tensors, resize)
        candidate = _run(recipe, plan, calibration, *context,
                         artifact=exports / "candidate.rknn" if exports else None)
        baseline = None
        if against is not None:
            baseline = _run(against, alternate, alt_calibration, *context,
                            artifact=exports / "baseline.rknn" if exports else None)
    report = evaluation_report(model_hash, manifest, tensor_hash, resize, candidate, baseline)
    if original_model is not None:
        from .drift import summarize_drift
        ledger = candidate.pop("drift")
        if (file_digest(original_model) != original_hash or file_digest(plan["model"]) != model_hash
                or proof["tensors_sha256"] != tensor_hash or
                any(item["max_abs"] > MAX_FLOAT_DRIFT for item in ledger["float"])):
            raise ValueError("拆分复测发现模型指纹、输入或浮点误差异常。")
        report["drift"] = {**ledger, "preflight": proof, "original_sha256": original_hash,
                           "transformed_sha256": model_hash, "samples": len(rows), "tensors_sha256": tensor_hash}
        summarize_drift(report)
    if class_labels is not None:
        attach(report, name, labels)
    return report
