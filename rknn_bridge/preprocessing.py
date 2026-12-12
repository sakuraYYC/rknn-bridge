"""Single-input media contracts shared by calibration, field batches and packaging."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .deployment import directory
from .json_input import read_json
from .recipe import write_json_new
from .validation import _read_tensor
from .voice_demo import SHAPE, voice_tensor


def validate_media(spec, port):
    if (not isinstance(spec, dict) or type(spec.get("schema_version")) is not int
            or spec.get("schema_version") != 1):
        raise ValueError("前处理合同需要 schema_version=1。")
    if spec.get("kind") == "pcm16":
        if (spec != {"schema_version": 1, "kind": "pcm16", "sample_rate": 16000, "channels": 1,
                     "samples": 16000} or port["shape"] != list(SHAPE) or port["dtype"] != "float32"):
            raise ValueError("音频合同需要单声道 16 kHz、1 秒 PCM16，且与 frame-energy 输入一致。")
        return spec
    if (set(spec) != {"schema_version", "kind", "color", "mode", "pad", "scale", "layout"}
            or spec["kind"] != "image" or spec["color"] not in ("L", "RGB", "BGR")
            or spec["mode"] not in ("letterbox", "stretch", "exact")
            or spec["layout"] not in ("NCHW", "NHWC")
            or port["layout"] not in (spec["layout"], "unknown")
            or type(spec["pad"]) is not int or not 0 <= spec["pad"] <= 255
            or type(spec["scale"]) not in (int, float) or not 0 < spec["scale"] <= 1
            or port["dtype"] not in ("float32", "uint8") or (port["dtype"] != "float32" and spec["scale"] != 1)):
        raise ValueError("图像合同须指定颜色顺序、缩放、填充、布局和正比例，且须匹配模型。")
    shape = port["shape"]
    if (not isinstance(shape, (list, tuple)) or len(shape) != 4 or shape[0] != 1
            or any(type(s) is not int or s <= 0 for s in shape)
            or shape[1 if spec["layout"] == "NCHW" else 3] != (1 if spec["color"] == "L" else 3)):
        raise ValueError("图像通道或 batch 与前处理合同不符。")
    return spec


def check_prepared(spec, rows):
    """A frozen media contract must never silently use the SDK's image loader."""
    parents = set()
    for row in rows:
        for src in row:
            if src.suffix.lower() != ".npy":
                raise ValueError("使用 --preprocess 时请先用 prepare-media 生成校准、验证、留出张量清单。")
            parents.add(src.parent)
    for folder in parents:
        saved = folder / "preprocess.json"
        if saved.exists() and read_json(saved) != spec:
            raise ValueError("输入张量旁的前处理记录与指定的冻结合同不匹配。")


def image_tensor(path, port, spec):
    validate_media(spec, port)
    shape = port["shape"]
    height, width = shape[2:] if spec["layout"] == "NCHW" else shape[1:3]
    with Image.open(path) as source:
        if (source.format not in {"PNG", "JPEG", "BMP"} or source.mode.startswith(("I", "F"))
                or (source.format == "PNG" and _png_depth(path) != 8)):
            raise ValueError("图像合同仅接受 8 位 PNG、JPEG 和 BMP。")
        image = ImageOps.exif_transpose(source).convert("L" if spec["color"] == "L" else "RGB")
    w, h = image.size
    if spec["mode"] == "exact" and (w, h) != (width, height):
        raise ValueError("原始图像大小与 exact 合同不一致。")
    if spec["mode"] == "letterbox":
        ratio = min(width / w, height / h)
        nw, nh = max(1, round(w * ratio)), max(1, round(h * ratio))
    else:
        nw, nh = width, height
    left, top = (width - nw) // 2, (height - nh) // 2
    image = image.resize((nw, nh), Image.Resampling.BILINEAR)
    fill = (spec["pad"],) * 3 if image.mode == "RGB" else spec["pad"]
    canvas = Image.new(image.mode, (width, height), fill)
    canvas.paste(image, (left, top))
    raw = np.asarray(canvas)
    if spec["color"] == "BGR":
        raw = raw[:, :, ::-1]
    elif spec["color"] == "L":
        raw = raw[..., None]
    if spec["layout"] == "NCHW":
        raw = raw.transpose(2, 0, 1)
    data = np.ascontiguousarray(raw[None], dtype=port["dtype"])
    if spec["scale"] != 1:
        data = data * np.float32(spec["scale"])
    transform = {"source_wh": [w, h], "scaled_wh": [nw, nh], "padding_ltrb":
                 [left, top, width - nw - left, height - nh - top], "scale_xy": [nw / w, nh / h]}
    return data, transform


def _png_depth(path):
    with Path(path).open("rb") as f:
        f.seek(24)
        return int.from_bytes(f.read(1), "big")


def restore_boxes(boxes, transform):
    """Convert detector xyxy to the EXIF-corrected original image coordinates."""
    arr = np.array(boxes, dtype=np.float64, copy=True)
    if arr.ndim != 2 or arr.shape[1] != 4 or not np.isfinite(arr).all():
        raise ValueError("需要有限的 N×4 xyxy 检测框。")
    for axis, limit in enumerate(transform["source_wh"]):
        arr[:, axis::2] = np.clip((arr[:, axis::2] - transform["padding_ltrb"][axis])
                                  / transform["scale_xy"][axis], 0, limit)
    return arr


def prepare_one(source, destination, port, media=None, resize=False):
    ext = source.suffix.lower()
    if ext == ".npy":
        arr = _read_tensor(source, port, resize)
        meta = {}
    elif ext == ".wav":
        if not media or media["kind"] != "pcm16":
            raise ValueError("录音回灌须使用已冻结的 PCM16 合同。")
        validate_media(media, port)
        voice_tensor(source, destination)
        return {}
    elif media and media["kind"] == "image":
        arr, meta = image_tensor(source, port, media)
    elif not media:
        arr, meta = _read_tensor(source, port, resize), {}
    else:
        raise ValueError("样本格式与冻结的前处理合同不符。")
    with destination.open("xb") as f:
        np.save(f, arr, allow_pickle=False)
    return meta


def prepare_media(recipe, sources, contract, output):
    from .recipe import read_recipe
    plan, _ = read_recipe(recipe)
    if len(plan["inputs"]) != 1 or not sources:
        raise ValueError("请给定单输入模型和非空媒体清单。")
    port = plan["inputs"][0]
    spec = validate_media(read_json(contract), port)
    with directory(output) as root:
        samples = []
        for i, source in enumerate(sources, 1):
            name = f"{i:06}.npy"
            transform = prepare_one(Path(source), root / name, port, spec)
            samples.append({"sample": i, "file": name, "transform": transform})
        (root / "dataset.txt").write_text("".join(r["file"] + "\n" for r in samples), encoding="ascii")
        write_json_new(root / "preprocess.json", spec)
        write_json_new(root / "transforms.json", samples)
    return Path(output) / "dataset.txt"


def prepare_input(package, sources, output):
    """Create a live batch using only a sealed package. It cannot serve as a holdout replay."""
    import tempfile
    from .board import store_sample
    from .deployment import verify_package
    from .fingerprints import file_digest

    package = Path(package)
    verify_package(package)
    contract = read_json(package / "contract.json")
    if len(contract["inputs"]) != 1 or not 1 <= len(sources) <= 1024:
        raise ValueError("新输入需要单输入部署包和 1–1024 个媒体或张量文件。")
    port = contract["inputs"][0]
    media = contract.get("media")
    if media:
        validate_media(media, port)
    batch = {"kind": "live_inputs", "schema_version": 1,
             "stamp_sha256": file_digest(package / "stamp.json"), "samples": []}
    with directory(output) as stage, tempfile.TemporaryDirectory() as tmp:
        for i, source in enumerate(sources, 1):
            dest = Path(tmp) / f"{i}.npy"
            transform = prepare_one(Path(source), dest, port, media, contract["resize"] == "bilinear")
            row = store_sample(stage, i, [dest])
            row.update(source_sha256=file_digest(source), transform=transform)
            batch["samples"].append(row)
        write_json_new(stage / "inputs.json", batch)
    return Path(output) / "inputs.json"
