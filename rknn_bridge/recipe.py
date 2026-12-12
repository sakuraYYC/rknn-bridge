"""Load and save portable JSON conversion recipes using the normal host planner."""

import json
import os
import sys
import tempfile
from pathlib import Path

from .plan import _collapse_extended_path, make_plan


_PLAN_FIELDS = {
    "quant_mode": "quant_mode",
    "algorithm": "quantized_algorithm",
    "granularity": "quantized_method",
    "dtype": "quantized_dtype",
    "mean": "mean_values",
    "std": "std_values",
    "keep_layers": "hybrid_layers",
    "quantize_layers": "quantize_layers",
}
_FIELDS = {"schema_version", "model", "target", "dataset", "shapes", *_PLAN_FIELDS}


def _portable_path(path, directory):
    absolute = Path(path).resolve()
    try:
        return Path(os.path.relpath(absolute, directory.resolve())).as_posix()
    except ValueError:  # Relative paths cannot span drive letters on Windows.
        return absolute.as_posix()


def _unique_keys(pairs):
    data = {}
    for key, value in pairs:
        if key in data:
            raise ValueError(f"配方含有重复键 {key!r}。")
        data[key] = value
    return data


def _nonempty_text(value):
    return isinstance(value, str) and bool(value.strip())


def _numeric_row(row):
    return isinstance(row, list) and bool(row) and all(
        type(v) in (int, float) and abs(v) <= sys.float_info.max for v in row
    )


def _resolve_path(value, parent):
    path = Path(value)
    if path.drive and not path.root:
        raise ValueError(f"配方路径不能使用依赖盘符当前目录的写法：{value!r}")
    return _collapse_extended_path(parent / path).resolve()


def _validate(data):
    if not isinstance(data, dict):
        raise ValueError("配方最外层应为 JSON 对象。")
    version = data.get("schema_version")
    if type(version) is not int or version != 1:
        raise ValueError("配方需要整数 schema_version=1。")
    unknown = data.keys() - _FIELDS
    if unknown:
        raise ValueError(f"配方含有未知字段：{', '.join(sorted(unknown))}。")
    for field in ("model", "target"):
        if not _nonempty_text(data.get(field)):
            raise ValueError(f"配方字段 {field} 应为非空字符串。")
    for field in ("dataset", "algorithm", "dtype", "granularity"):
        if data.get(field) is not None and not _nonempty_text(data[field]):
            raise ValueError(f"配方字段 {field} 应为非空字符串或 null。")
    if "quant_mode" in data and not _nonempty_text(data["quant_mode"]):
        raise ValueError("配方字段 quant_mode 应为量化模式名。")

    shapes = data.get("shapes", {})
    if not isinstance(shapes, dict):
        raise ValueError("配方字段 shapes 应为从输入名到尺寸数组的对象。")
    for name, dims in shapes.items():
        if not _nonempty_text(name) or not isinstance(dims, list) or not dims or any(
            type(dim) is not int or dim <= 0 for dim in dims
        ):
            raise ValueError(f"shapes 中的 {name!r} 应有非空名称和正整数尺寸数组。")
    for field in ("mean", "std"):
        if field not in data:
            continue
        rows = data[field]
        if not isinstance(rows, list) or not rows or not all(_numeric_row(row) for row in rows):
            raise ValueError(f"配方字段 {field} 应为按输入分组的有限数值数组。")
    for field in ("keep_layers", "quantize_layers"):
        items = data.get(field, [])
        if not isinstance(items, list) or not all(_nonempty_text(item) for item in items):
            raise ValueError(f"配方字段 {field} 应为 SDK 层名或前缀的字符串数组。")
    if data.get("quant_mode") == "hybrid" and not (data.get("keep_layers") or data.get("quantize_layers")):
        raise ValueError("混合量化配方需要通过 keep_layers 或 quantize_layers 选择层。")


def save_recipe(path, plan, dataset=None):
    """Save the plan's user-controlled inputs and return the new file path."""
    path = Path(path).absolute()
    if bool(plan["calibration_rows"]) != (dataset is not None):
        raise ValueError("配方中的校准清单路径须与当前转换计划一致。")
    data = {
        "schema_version": 1,
        "model": _portable_path(plan["model"], path.parent),
        "target": plan["target"],
    }
    if dataset is not None:
        data["dataset"] = _portable_path(dataset, path.parent)
    shapes = {v["name"]: v["shape"] for v in plan["inputs"] if v["specialized"]}
    if shapes:
        data["shapes"] = shapes
    data.update({field: plan[key] for field, key in _PLAN_FIELDS.items() if key in plan})
    _validate(data)
    return write_json_new(path, data)


def write_json_new(path, value):
    """Atomically publish a new UTF-8 JSON file alongside existing user files."""
    payload = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    return write_text_new(path, payload)


def write_text_new(path, payload):
    path = Path(path).absolute()
    if os.path.lexists(path):
        raise FileExistsError(f"文件已存在：{path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, staging = tempfile.mkstemp(dir=path.parent, prefix=".rknn-text-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(payload)
        # A concurrent save must never replace a previously published file.
        if os.name == "nt":
            os.rename(staging, path)
        else:
            os.link(staging, path)
    finally:
        Path(staging).unlink(missing_ok=True)
    return path


def read_recipe(path, *, include_dataset=False):
    """Reinspect the model and return (plan, samples), optionally with the dataset path."""
    path = Path(path).absolute()
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_keys)
    except json.JSONDecodeError as exc:
        raise ValueError(f"配方 {path} 第 {exc.lineno} 行第 {exc.colno} 列的 JSON 无效。") from exc
    _validate(data)
    model = _resolve_path(data["model"], path.parent)
    dataset = _resolve_path(data["dataset"], path.parent) if data.get("dataset") is not None else None
    shapes = [f"{name}={','.join(map(str, dims))}" for name, dims in data.get("shapes", {}).items()]
    plan, samples = make_plan(
        model, data["target"], shapes, dataset,
        mean=json.dumps(data["mean"]) if "mean" in data else None,
        std=json.dumps(data["std"]) if "std" in data else None,
        mode=data.get("quant_mode", "auto"), algorithm=data.get("algorithm"),
        granularity=data.get("granularity"), dtype=data.get("dtype"),
        keep_layers=data.get("keep_layers", []), quantize_layers=data.get("quantize_layers", []),
    )
    if include_dataset:
        return plan, samples, dataset
    return plan, samples
