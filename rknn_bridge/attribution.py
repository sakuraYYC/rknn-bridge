"""Frozen single-sample FP16 interventions. They never participate in selection."""

import math
import tempfile
from pathlib import Path

from .assessment import assess
from .fingerprints import DatasetFingerprints, dataset_signature, file_digest
from .json_input import canonical_digest, read_json
from .plan import read_dataset
from .recipe import read_recipe, save_recipe, write_json_new
from .search import layer_names
from .study import decide, validate_study
from .validation import prepare_validation


def _same(actual, expected):
    return math.isclose(actual, expected, rel_tol=1e-7, abs_tol=1e-13)


def _sse(metric):
    return metric["rmse"] ** 2 * metric["elements"]


def _as_float(value):
    if type(value) not in (float, int) or not 0 <= value < float("inf"):
        raise ValueError("样本归因的平方误差须为有限非负数。")
    return float(value)


def validate_attribution(record, study):
    """Recompute every delta against the original, never add interventions together."""
    if not isinstance(record, dict) or record.get("study_sha256") != canonical_digest(study):
        raise ValueError("归因表与当前实验指纹不一致。")
    selected = decide(study)["selected"]
    trial = next((t for t in study["trials"] if t["id"] == selected), None)
    output, sample = record.get("output"), record.get("sample")
    final = study["confirmation"]
    if (not trial or not final or not isinstance(output, str) or output not in final["holdout"]
            or type(sample) is not int or not 1 <= sample <= study["splits"]["holdout"]["rows"]):
        raise ValueError("归因需要有效的复核输出和留出样本编号。")
    elements = record.get("elements")
    if type(elements) is not int or not 1 <= elements <= 2**53 - 1:
        raise ValueError("平方误差元素总数无效。")
    total = final["holdout"][output] ** 2 * elements
    base = _as_float(record.get("sample_sse"))
    share = _as_float(record.get("share"))
    if not total or not base or not _same(share, base / total) or share > 1:
        raise ValueError("单样本平方误差贡献与完整留出集不一致。")
    rows = record.get("interventions")
    if not isinstance(rows, list) or len(rows) != len(study["groups"]):
        raise ValueError("须为原实验的每个分组保留一次干预。")
    normalized = []
    for i, group in enumerate(study["groups"]):
        item = rows[i]
        if not isinstance(item, dict) or item.get("name") != group["name"]:
            raise ValueError("干预层名与实验分组不一致。")
        changed = _as_float(item.get("sse"))
        decrease = (base - changed) / base
        if not math.isfinite(decrease):
            raise ValueError("归因比率超出可表示范围。")
        normalized.append({"name": group["name"], "layers": group["layers"],
                           "precision": "int8" if i in trial["groups"] else "fp16",
                           "sse": changed, "reduction": decrease,
                           "fraction_of_total_saved": (base - changed) / total})
    return {"schema_version": 1, "kind": "rknn-bridge.attribution", "study_sha256": canonical_digest(study),
            "output": output, "sample": sample, "elements": elements, "sample_sse": base,
            "holdout_sse": total, "share": base / total, "interventions": normalized}


def attribute(study_path, holdout, output, *, port=None):
    """Isolate the largest squared-error row in one output of the frozen retest."""
    folder = Path(study_path).parent
    study = validate_study(read_json(study_path))
    final = study["confirmation"]
    if not final:
        raise ValueError("该实验没有独立留出复核。")
    if port is None:
        if len(final["holdout"]) != 1:
            raise ValueError("多输出实验请用 --port 指定要归因的输出。")
        port = next(iter(final["holdout"]))
    report = read_json(folder / "holdout.json")
    if (port not in final["holdout"] or report["model_sha256"] != study["model_sha256"]
            or report["validation_tensors_sha256"] != study["splits"]["holdout"]["sha256"]):
        raise ValueError("留出报告、模型或输出名不匹配。")
    metric = next((m for m in report["candidate"]["outputs"] if m["name"] == port), {})
    peak = metric.get("squared_error_peak")
    if not peak or not peak["share"] or metric["rmse"] != final["holdout"][port]:
        raise ValueError("没有可归因的平方误差峰值，请用当前版本重新复核。")
    index = peak["sample"]
    trial = next(t for t in study["trials"] if t["id"] == final["id"])
    selected = set(trial["groups"])
    plan, calibration, dataset = read_recipe(folder / "T00.json", include_dataset=True)
    if (plan["quant_mode"] != "ptq" or file_digest(plan["model"]) != study["model_sha256"]
            or plan["target"] != study["target"] or plan["version"] != study["sdk_version"]
            or dataset_signature(DatasetFingerprints().rows(calibration)) != study["splits"]["calibration"]["sha256"]):
        raise ValueError("模型、芯片、工具包版本或校准清单已变更。")
    rows = read_dataset(Path(holdout), len(plan["inputs"]))
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        prepared = prepare_validation(plan, rows, root, resize=study["resize"])
        if (dataset_signature(DatasetFingerprints().rows(prepared)) != study["splits"]["holdout"]["sha256"]
                or type(index) is not int or not 1 <= index <= len(prepared)):
            raise ValueError("留出数据已更改或样本编号越界。")
        one = prepared[index - 1]
        manifest = root / "sample.txt"
        manifest.write_text(" ".join(p.relative_to(root).as_posix() for p in one) + "\n", encoding="ascii")
        # A relative one-row manifest is the only validation data given to each compiler.
        def evaluate(indices, variant):
            config = dict(plan)
            if indices:
                config.update(quant_mode="hybrid", hybrid_layers=layer_names(study["groups"], indices))
            path = save_recipe(root / variant, config, dataset)
            result = assess(path, manifest)
            if (result["model_sha256"] != study["model_sha256"] or result["candidate"]["samples"] != 1 or
                    result["candidate"]["calibration_content_sha256"] != study["splits"]["calibration"]["sha256"]):
                raise ValueError("单样本复测条件发生变化。")
            return _sse(next(m for m in result["candidate"]["outputs"] if m["name"] == port))

        base = evaluate(selected, "frozen.json")
        if not _same(base, _sse(metric) * peak["share"]):
            raise ValueError("复跑的平方误差与原始样本占比不一致。")
        interventions = []
        for i, group in enumerate(study["groups"]):
            measured = evaluate(selected ^ {i}, f"group-{i}.json")
            interventions.append({"name": group["name"], "sse": measured})
        # Final A/B/A check. A reverted toggle must restore the original result.
        if not _same(evaluate(selected, "restored.json"), base):
            raise ValueError("撤销高精度干预后未复现原始误差。")
        record = validate_attribution(dict(study_sha256=canonical_digest(study), output=port, sample=index,
                                           elements=metric["elements"], sample_sse=base, share=peak["share"],
                                           interventions=interventions), study)
    write_json_new(output, record)
    return record
