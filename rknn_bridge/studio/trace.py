"""Look up a numbered validation/holdout row in the immutable task inputs."""

import hashlib
import re

import numpy as np
from PIL import Image

from ..classification import prediction_rows, summarize
from ..json_input import canonical_digest, read_json
from .bundle import artifact_path
from .data import _thumbnail, envelope, tensor_picture
from .files import SHA, local, state, verify_file
from .manifests import PARTS


def _rows(task, result):
    dataset = result.get("dataset")
    if not dataset:
        raise ValueError("本次任务未准备样本。")
    project = task.parent.parent
    folder = local(project, "sets", dataset["key"])
    data = read_json(verify_file(local(folder, "dataset.json"), dataset["sha256"]))
    if data["key"] != dataset["key"] or data["summary"]["splits"] != dataset["splits"]:
        raise ValueError("数据集划分记录与任务不一致。")

    def checked(name):
        return verify_file(local(folder, name), data["files"][name])

    info = read_json(checked("samples.json"))
    sources = {r["sha256"]: r["name"] for r in state(project)["samples"]}
    groups = {part: [] for part in PARTS}
    for row in info["rows"]:
        if (
            row["part"] not in groups
            or not re.fullmatch(r"[0-9]{6}\.npy", row["file"])
            or not SHA.fullmatch(row["tensor"])
            or not SHA.fullmatch(row["source"])
        ):
            raise ValueError("样本索引格式无效。")
        rows = groups[row["part"]]
        rows.append({"number": len(rows) + 1, "name": sources.get(row["source"]), **row})
    for part, rows in groups.items():
        rec = dataset["splits"][part]
        if (
            rec["count"] != len(rows)
            or canonical_digest([r["tensor"] for r in rows]) != rec["sha256"]
            or rows
            and checked(part + ".txt").read_text(encoding="utf-8").splitlines()
            != [r["file"] for r in rows]
        ):
            raise ValueError("样本编号或内容顺序与当前任务不匹配。")
    return groups, checked


def report_data(task, result, part):
    if part not in ("validation", "holdout") or part not in result:
        return None
    name = "report.json" if result["action"] == "evaluate" else part + ".json"
    report = read_json(artifact_path(task, result, name))
    if (
        report["validation_tensors_sha256"] != result[part]["tensor_sha256"]
        or report["candidate"]["samples"] != result[part]["samples"]
    ):
        raise ValueError("报告的张量指纹或样本数量不符。")
    return report


def peaks(report):
    found = []
    for output in report["candidate"]["outputs"]:
        peak = output.get("squared_error_peak")
        if peak and peak["share"] > 0:
            found.append({"name": output["name"], "number": peak["sample"], "share": peak["share"]})
    return found


def index(task, result):
    groups, _ = _rows(task, result)
    if result.get("baseline", {}).get("classification"):
        from .review import checked_records

        checked_records(task, result)
        preds = result["baseline"]["classification"]["predictions"]
        for row, pred in zip(groups["validation"], preds, strict=True):
            if row["number"] != pred["sample"] or row["label"] != pred["label"]:
                raise ValueError("浮点预测和输入样本不匹配。")
            row["prediction"] = {
                "float": pred["top1"],
                "status": "float_ok" if row["label"] == pred["top1"] else "float_wrong",
            }
    for part, rows in groups.items():
        if not (report := report_data(task, result, part)):
            continue
        if len(rows) != report["candidate"]["samples"]:
            raise ValueError("报告样本与任务清单不匹配。")
        if cls := report.get("classification"):
            summarize(cls, len(rows), "baseline" in report)
            for row, scores in zip(rows, prediction_rows(cls), strict=True):
                truth, a, b = scores["truth"], scores["float"], scores["quantized"]
                if row["label"] != truth:
                    raise ValueError("报告标签与任务样本不一致。")
                status = (
                    "same" if a == b else "new" if a == truth else "rescued" if b == truth else "changed"
                )
                row.update(prediction={"float": a, "candidate": b, "status": status})
        for peak in peaks(report):
            rows[peak["number"] - 1].setdefault("peaks", []).append(peak)
    return {"parts": groups, "fixed": {k: [r["source"] for r in rows] for k, rows in groups.items()}}


def preview(task, result, part, number):
    groups, checked = _rows(task, result)
    if part not in groups or not 1 <= number <= len(groups[part]):
        raise ValueError("样本编号超出范围。")
    row = groups[part][number - 1]
    cfg = read_json(artifact_path(task, result, "settings.json"))
    values = np.load(checked(row["file"]), allow_pickle=False, mmap_mode="r")
    if hashlib.sha256(memoryview(values).cast("B")).hexdigest() != row["tensor"]:
        raise ValueError("当前张量内容与任务中的指纹不一致。")
    media = cfg["media"]
    visual = {"shape": list(values.shape), "dtype": str(values.dtype), "tensor": row["tensor"]}
    if media and media["kind"] == "image":
        visual["image"] = tensor_picture(values, media)
        visual["caption"] = "按任务保存的颜色顺序与倍率还原"
    elif (
        not media
        and values.ndim == 4
        and values.shape[0] == 1
        and 1 in (values.shape[1], values.shape[-1])
        and row["max"] > row["min"]
    ):
        # A 2D signal need not be an image. Make the interpretation explicit.
        plane = values[0, 0] if values.shape[1] == 1 else values[0, :, :, 0]
        if 1 < min(plane.shape) and max(plane.shape) <= 4096:
            raw = plane.astype(np.float64)
            pixels = ((raw - raw.min()) / (raw.max() - raw.min()) * 255).clip(0, 255).astype(np.uint8)
            visual["image"] = _thumbnail(Image.fromarray(pixels))
            visual["caption"] = "单通道张量 · 按此样本最小值和最大值映射为灰度"
    if "image" not in visual:
        visual.update(min=row["min"], max=row["max"], envelope=envelope(values))
    return visual
