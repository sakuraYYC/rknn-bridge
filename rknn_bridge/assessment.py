"""Compare compiler configurations on the same raw validation tensors."""

import json
import os
import tempfile
from pathlib import Path

from .fingerprints import DatasetFingerprints, dataset_signature, file_digest
from .plan import read_dataset
from .recipe import read_recipe
from .runner import worker_result
from .validation import prepare_validation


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


def _run(recipe, plan, calibration, folder, rows, manifest, fingerprints, validation_keys):
    calibration_keys = fingerprints.rows(calibration)
    calibrated = set(calibration_keys)
    with worker_result(dict(plan, operation="evaluate"), calibration, None, "report.json",
                       validation_dir=folder) as path:
        metrics = json.loads(path.read_text(encoding="utf-8"))
    expected = [output["name"] for output in plan["outputs"]]
    if metrics.get("samples") != len(rows) or [o["name"] for o in metrics["outputs"]] != expected:
        raise ValueError("模拟器的输出清单或样本数与评估计划不符。")
    for output in metrics["outputs"]:
        index = output["worst_sample"]
        if not isinstance(index, int) or not 1 <= index <= len(rows):
            raise ValueError("模拟器报告返回了无效的验证样本编号。")
        output["worst_sample_inputs"] = [manifest_label(p, manifest.parent) for p in rows[index - 1]]
    settings = ("target", "family", "version", "quant_mode", "quantized_dtype", "quantized_algorithm",
                "quantized_method", "mean_values", "std_values", "hybrid_layers", "quantize_layers")
    return {
        "recipe": str(Path(recipe).resolve()),
        "settings": {k: plan[k] for k in settings if k in plan},
        "calibration_rows": len(calibration),
        "calibration_content_sha256": dataset_signature(calibration_keys),
        "validation_rows_matching_calibration_content": sum(key in calibrated for key in validation_keys),
        **metrics,
    }


def assess(recipe, validation, *, against=None, resize=False):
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
    fingerprints = DatasetFingerprints()
    validation_keys = fingerprints.rows(rows)
    with tempfile.TemporaryDirectory(prefix="rknn-eval-") as scratch:
        folder = Path(scratch)
        tensors = prepare_validation(plan, rows, folder, resize=resize)
        with (folder / "validation.txt").open("w", encoding="ascii", newline="\n") as stream:
            for group in tensors:
                paths = ["/validation/" + p.relative_to(folder).as_posix() for p in group]
                stream.write(" ".join(paths) + "\n")
        report = {
            "schema_version": 1, "reference": "ONNX Runtime CPU", "backend": "RKNN-Toolkit2 PC simulator",
            "model_sha256": model_hash, "validation_manifest": str(manifest),
            "validation_tensors_sha256": dataset_signature(fingerprints.rows(tensors)),
            "image_resize": "bilinear_stretch" if resize else "exact",
            "candidate": _run(recipe, plan, calibration, folder, rows, manifest, fingerprints, validation_keys),
        }
        if against is not None:
            baseline = _run(against, alternate, alt_calibration, folder, rows, manifest, fingerprints, validation_keys)
            report["baseline"] = baseline
            report["candidate_minus_baseline"] = [
                {"name": actual["name"], "mae_delta": actual["mae"] - prior["mae"],
                 "rmse_delta": actual["rmse"] - prior["rmse"]}
                for actual, prior in zip(report["candidate"]["outputs"], baseline["outputs"])
            ]
    return report
