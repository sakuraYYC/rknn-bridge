"""Resolve names in user manifests once. Persist only ordered content fingerprints."""

import csv
import re
from io import StringIO

from ..json_input import parse_json
from .files import MAX_SOURCES, MIB

PARTS = ("calibration", "validation", "holdout")
ALIASES = dict(zip(("校准", "验证", "留出"), PARTS, strict=True))


def validate_split(fixed, samples):
    if not isinstance(fixed, dict) or set(fixed) != set(PARTS):
        raise ValueError("固定清单须包含 calibration、validation 和 holdout 三个列表。")
    if any(
        not isinstance(group, list) or not all(isinstance(s, str) for s in group)
        for group in fixed.values()
    ):
        raise ValueError("每组都需要按顺序列出样本指纹。")
    keys = [s for group in fixed.values() for s in group]
    if not keys or len(keys) != len(set(keys)):
        raise ValueError("固定清单不能为空，同一样本不能重复或跨组出现。")
    if set(keys) - {s["sha256"] for s in samples}:
        raise ValueError("固定清单中存在未知或已移除的样本，请重新匹配。")


def validate_values(values, samples, fixed):
    valid = {s["sha256"] for s in samples}
    required = valid if not fixed else set(fixed["validation"] + fixed["holdout"])
    if not values or not required.issubset(values) or set(values) - valid:
        raise ValueError("标注需要覆盖全部样本。固定划分时至少覆盖验证和留出样本。")


def _rows(text, fixed):
    if text.startswith("{"):
        data = parse_json(text)
        if not fixed:
            yield from ((key, None, value) for key, value in data.items())
            return
        if (
            not isinstance(data, dict)
            or set(data) != set(PARTS)
            or not all(isinstance(v, list) for v in data.values())
        ):
            raise ValueError("划分 JSON 需要 calibration、validation 和 holdout 三个数组。")
        for part, keys in data.items():
            yield from ((key, part, None) for key in keys)
        return
    try:
        for i, row in enumerate(csv.reader(StringIO(text), strict=True), 1):
            if not row:
                continue
            row = [v.strip() for v in row]
            if i == 1 and (
                row in (["source", "split"], ["source", "split", "label"])
                if fixed
                else row == ["source", "label"]
            ):
                continue
            if len(row) not in ((2, 3) if fixed else (2,)):
                raise ValueError(f"第 {i} 行列数不正确。文件名含英文逗号时请用双引号包裹。")
            key, value = row[0], row[-1]
            label = None
            if not fixed or len(row) == 3 and value:
                if not re.fullmatch("[0-9]{1,10}", value):
                    raise ValueError(f"第 {i} 行的类别需要非负整数。")
                label = int(value)
            yield key, row[1] if fixed else None, label
    except csv.Error as exc:
        raise ValueError("无法解析 CSV，请检查引号和分隔符。") from exc


def match(project, data):
    kind, text = data.get("kind"), data.get("text")
    if kind not in ("split", "labels") or not isinstance(text, str) or len(text.encode()) > 2 * MIB:
        raise ValueError("请使用 2 MiB 以内的 UTF-8 清单。")
    fixed = kind == "split"
    rows = project["samples"]
    names, hashes = {}, {s["sha256"] for s in rows}
    for row in rows:
        names[row["name"]] = None if row["name"] in names else row["sha256"]
    split = {part: [] for part in PARTS} if fixed else data.get("fixed")
    if not fixed and split is not None:
        validate_split(split, rows)
    labels = {}
    seen = set()
    for key, part, label in _rows(text.lstrip("\ufeff").strip(), fixed):
        if not isinstance(key, str):
            raise ValueError("请使用文件名或完整 SHA-256 作为样本标识。")
        sha = key if key in hashes else names.get(key)
        if not sha:
            raise ValueError(f"样本不存在或同名，请改用完整 SHA-256。{key[:150]}")
        if sha in seen or len(seen) >= MAX_SOURCES:
            raise ValueError("同一份样本只能出现在清单中一次。")
        seen.add(sha)
        if fixed:
            part = ALIASES.get(part, part)
            if part not in PARTS:
                raise ValueError("划分需填写校准、验证或留出。")
            split[part].append(sha)
        if label is not None or not fixed:
            if type(label) is not int or not 0 <= label <= 2**31 - 1:
                raise ValueError("请提供有效的非负整数类别。")
            labels[sha] = label
    if fixed:
        validate_split(split, rows)
    if labels or not fixed:
        validate_values(labels, rows, split)
    return {"fixed": split, "values": labels or None}
