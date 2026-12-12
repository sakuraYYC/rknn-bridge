"""Content-addressed tensor preparation. Partition by content, never by upload order."""

import base64
import hashlib
import math
import re
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from ..classification import read_labels
from ..deployment import directory
from ..fingerprints import file_digest
from ..json_input import canonical_digest, read_json
from ..preprocessing import prepare_one
from ..recipe import write_json_new, write_text_new
from .files import MAX_PIXELS, MAX_TENSORS, SHA, local, space, verify_file
from .manifests import PARTS
from .projects import source_digest
from .settings import checked


def _key(project, config, port):
    spec = {k: config[k] for k in ("media", "limit", "validation", "holdout", "seed", "labels")}
    if config.get("fixed"):
        spec["fixed"] = config["fixed"]
        del spec["seed"]
    return canonical_digest(
        {
            "format": 2,
            "sources": source_digest(project),
            "port": port,
            "options": spec,
            "calibrate": config["mode"] != "none",
        }
    )


def _tensor_row(source, path, port, media):
    try:
        transform = prepare_one(source, path, port, media)
        values = np.load(path, mmap_mode="r", allow_pickle=False)
        if not np.isfinite(values).all():
            raise ValueError("预处理出现非有限数，请核对缩放值。")
        return {
            "content": hashlib.sha256(memoryview(values).cast("B")).hexdigest(),
            "min": float(values.min()),
            "max": float(values.max()),
            "transform": transform,
        }
    except (ValueError, OSError, SyntaxError, EOFError, TypeError, OverflowError) as exc:
        raise ValueError(f"输入无法按指定形状与数据类型预处理。{exc}") from exc


def _check_size(port, media, count):
    size = math.prod(port["shape"]) * np.dtype(port["dtype"]).itemsize
    if (
        size <= 0
        or size * count > MAX_TENSORS
        or size > 256 * 1024**2
        or (media and media["kind"] == "image" and math.prod(port["shape"]) > 3 * MAX_PIXELS)
    ):
        raise ValueError(
            "输入尺寸过大。每个张量上限为 256 MiB，一次准备最多 4 GiB，请减少样本或调整尺寸。"
        )
    return size


def _thumbnail(image):
    image.thumbnail((240, 180), Image.Resampling.BILINEAR)
    return {
        "width": image.width,
        "height": image.height,
        "rgba": base64.b64encode(image.convert("RGBA").tobytes()).decode("ascii"),
    }


def tensor_picture(values, media):
    channels = values[0].transpose(1, 2, 0) if media["layout"] == "NCHW" else values[0]
    pixels = np.rint(channels / np.float32(media["scale"])).clip(0, 255).astype(np.uint8)
    if media["color"] == "L":
        pixels = pixels[:, :, 0]
    elif media["color"] == "BGR":
        pixels = pixels[:, :, ::-1]
    return _thumbnail(Image.fromarray(pixels))


def envelope(values):
    return [
        [float(chunk.min()), float(chunk.max())]
        for chunk in np.array_split(values.reshape(-1), min(values.size, 280))
    ]


def preview(root, project, data):
    """Use the actual preparation path. No sample is cached or added to a split."""
    row = next((s for s in project["samples"] if s["id"] == data.get("id")), None)
    if row is None:
        raise ValueError("请先选择项目中的一个样本。")
    config, ports = checked(
        project,
        "plan",
        {
            "target": data.get("target"),
            "mode": "ptq",
            "shapes": data.get("shapes"),
            "media": data.get("media"),
        },
    )
    port, media = ports[0], config["media"]
    space(root, _check_size(port, media, 1) + 256)
    source = verify_file(local(root, "sources", row["id"] + row["suffix"]), row["sha256"])
    with tempfile.TemporaryDirectory(dir=root, prefix=".preview-") as tmp:
        path = Path(tmp) / "tensor.npy"
        result = _tensor_row(source, path, port, media)
        values = np.load(path, allow_pickle=False)
        result.update(shape=list(values.shape), dtype=str(values.dtype))
        if row["kind"] == "image":
            from PIL import ImageOps

            with Image.open(source) as original:
                result["source"] = _thumbnail(ImageOps.exif_transpose(original))
            channels = values[0].transpose(1, 2, 0) if media["layout"] == "NCHW" else values[0]
            result["channels"] = [
                {"name": key, "min": float(a.min()), "max": float(a.max())}
                for key, a in zip(media["color"], np.moveaxis(channels, 2, 0), strict=True)
            ]
            result["prepared"] = tensor_picture(values, media)
        else:
            result["envelope"] = envelope(values)
        return result


def _materialize(project, root, dest, config, port, progress):
    media = config["media"]
    entries = project["samples"]
    split = config.get("fixed")
    if split:
        index = {s["sha256"]: s for s in entries}
        keys = (
            split["holdout"]
            + split["validation"]
            + (split["calibration"] if config["mode"] != "none" else [])
        )
        ordered = [index[k] for k in keys]
    else:
        ordered = sorted(entries, key=lambda s: canonical_digest([config["seed"], s["sha256"]]))
    size = _check_size(port, media, len(ordered))
    space(dest, len(ordered) * (size + 256))
    tensors = {}
    duplicates = []
    labels = config["labels"]
    for index, row in enumerate(ordered):
        if index % max(1, len(ordered) // 20) == 0:
            progress("samples", f"准备样本 {index + 1}/{len(ordered)}")
        src = verify_file(local(root, "sources", row["id"] + row["suffix"]), row["sha256"])
        path = dest / f"{len(tensors) + 1:06}.npy"
        try:
            item = _tensor_row(src, path, port, media)
        except ValueError as exc:
            raise ValueError(f"样本 {row['name']} 读取失败。{exc}") from exc
        key = item.pop("content")
        target = labels["values"].get(row["sha256"]) if labels else None
        if key in tensors:
            if split:
                raise ValueError(
                    f"固定清单中的 {row['name']} 与其他样本转换后的张量相同。为保留编号，已停止执行。"
                )
            if tensors[key]["label"] != target:
                raise ValueError("两个预处理后相同的张量具有不同标注，请核对输入和标签。")
            duplicates.append({"source": row["sha256"], "same_as": tensors[key]["source"]})
            path.unlink()
        else:
            tensors[key] = dict(item, source=row["sha256"], file=path.name, label=target, tensor=key)

    distinct = list(tensors.values())
    h = config["holdout"]
    v = config["validation"]
    available = len(distinct) - h - v
    count = config["limit"] or available
    if config["mode"] == "none":
        count = 0
    if available < count or (config["mode"] != "none" and count < 1):
        raise ValueError(
            f"预处理后仅剩 {len(distinct)} 个独立样本，发现 {len(duplicates)} 个重复输入。"
            "请补充不同样本或减少各组数量。"
        )
    splits = {
        "holdout": distinct[:h],
        "validation": distinct[h : h + v],
        "calibration": distinct[h + v : h + v + count],
    }
    for unused in distinct[h + v + count :]:
        (dest / unused["file"]).unlink()
    if media:
        write_json_new(dest / "preprocess.json", media)
    descriptions = {}
    for part, rows in splits.items():
        descriptions[part] = {"count": len(rows), "sha256": canonical_digest([s["tensor"] for s in rows])}
        if not rows:
            continue
        write_text_new(dest / (part + ".txt"), "".join(s["file"] + "\n" for s in rows))
        if labels and part != "calibration":
            write_json_new(
                dest / (part + "-labels.json"),
                {
                    "schema_version": 1,
                    "output": labels["output"],
                    "labels": {s["file"]: s["label"] for s in rows},
                },
            )
    used = [dict(row, part=k) for k, group in splits.items() for row in group]
    write_json_new(dest / "samples.json", {"rows": used, "duplicates": duplicates})
    return {
        "total": len(entries),
        "unique": len(tensors),
        "duplicates": len(duplicates),
        "unused": len(entries) - len(duplicates) - len(used),
        "splits": descriptions,
        "fixed": bool(split),
        "min": min(r["min"] for r in used),
        "max": max(r["max"] for r in used),
        "bytes": sum(p.stat().st_size for p in dest.glob("*.npy")),
    }


def checked_set(root, key, expected=None):
    if not isinstance(key, str) or not SHA.fullmatch(key):
        raise ValueError("数据集编号无效。")
    path = local(root, "sets", key)
    manifest = local(path, "dataset.json")
    if expected is None:
        # At first reuse there may be no earlier job receipt (e.g. a cancelled compile).
        # Publish a detached digest in the same atomic directory as the new dataset.
        digest = local(path, "dataset.sha256", exists=False)
        if not digest.is_file() or digest.stat().st_size > 80:
            raise ValueError("数据集索引缺少有效的 SHA-256 记录。")
        expected = digest.read_text(encoding="ascii").strip()
    verify_file(manifest, expected)
    data = read_json(manifest)
    if (
        not isinstance(data, dict)
        or data.get("key") != key
        or data.get("schema_version") != 1
        or not isinstance(data.get("files"), dict)
        or "samples.json" not in data["files"]
    ):
        raise ValueError("数据集记录与当前输入不符。")
    for filename, sha in data["files"].items():
        verify_file(local(path, filename), sha)
    used = set()
    for part in PARTS:
        count = data["summary"]["splits"][part]["count"]
        name = part + ".txt"
        if type(count) is not int or count < 0 or bool(count) != (name in data["files"]):
            raise ValueError("数据集分组数量与索引不一致。")
        if count:
            rows = local(path, name).read_text(encoding="utf-8").splitlines()
            if (
                len(rows) != count
                or len(set(rows)) != count
                or used.intersection(rows)
                or any(
                    row not in data["files"] or not re.fullmatch(r"[0-9]{6}\.npy", row) for row in rows
                )
            ):
                raise ValueError("样本清单重复或引用了未核验的文件。")
            used.update(rows)
    if used != {f for f in data["files"] if f.endswith(".npy")}:
        raise ValueError("数据集分组与张量文件清单不一致。")
    return path, data


def prepare(root, project, config, ports, progress):
    if config["mode"] == "none" and not config["validation"] and not config["holdout"]:
        return None, None
    key = _key(project, config, ports[0])
    target = local(root, "sets", key, exists=False)
    reused = target.exists()
    if not reused:
        with directory(target) as dest:
            summary = _materialize(project, root, dest, config, ports[0], progress)
            files = {p.name: file_digest(p) for p in sorted(dest.iterdir())}
            write_json_new(
                dest / "dataset.json",
                {"schema_version": 1, "key": key, "summary": summary, "files": files},
            )
            write_text_new(dest / "dataset.sha256", file_digest(dest / "dataset.json") + "\n")
    else:
        progress("samples", "正在核对已准备的数据指纹")
        for row in project["samples"]:
            verify_file(local(root, "sources", row["id"] + row["suffix"]), row["sha256"])
    path, record = checked_set(root, key)
    if config["labels"]:
        for part in ("validation", "holdout"):
            if config[part]:
                read_labels(path / (part + "-labels.json"), path / (part + ".txt"), project["info"])
    return path, {
        **record["summary"],
        "key": key,
        "sha256": file_digest(path / "dataset.json"),
        "reused": reused,
    }
