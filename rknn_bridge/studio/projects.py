"""Model and sample import. No user-supplied path is resolved on the server."""

import os
import tempfile
import wave
from collections import Counter
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from ..demo import make_model
from ..deployment import directory
from ..inspect_model import inspect_model
from ..json_input import canonical_digest
from ..preprocessing import _png_depth
from .files import (
    EXTENSIONS,
    MAX_MODEL,
    MAX_PIXELS,
    MAX_RAW,
    MAX_SAMPLE,
    MAX_SOURCES,
    atomic,
    display_name,
    local,
    new_id,
    now,
    receive,
    state,
)


def source_digest(project):
    return canonical_digest([project["model_sha256"], sorted(r["sha256"] for r in project["samples"])])


def summary(project):
    info = project["info"]
    if (
        not isinstance(project["name"], str)
        or any(
            type(project[k]) not in (int, float) or not 0 <= project[k] < 10**12
            for k in ("created", "changed")
        )
        or type(project["bytes"]) is not int
        or type(project["revision"]) is not int
        or not isinstance(project["samples"], list)
        or type(info["graph"]["nodes"]) is not int
        or any(type(s["bytes"]) is not int for s in project["samples"])
    ):
        raise ValueError("项目索引损坏，请检查此工作区的项目记录。")
    display_name(project["name"])
    return {
        **{
            k: project[k]
            for k in ("id", "name", "created", "changed", "revision", "bytes", "model_sha256", "demo")
        },
        "nodes": info["graph"]["nodes"],
        "samples": len(project["samples"]),
        "sample_bytes": sum(x["bytes"] for x in project["samples"]),
        "ports": [len(info["inputs"]), len(info["outputs"])],
    }


def _properties(path, kind):
    if kind == "image":
        try:
            with Image.open(path) as image:
                if image.width * image.height > MAX_PIXELS:
                    raise ValueError(f"图像须小于或等于 {MAX_PIXELS:,} 像素。")
                if (
                    image.format not in {"PNG", "JPEG", "BMP"}
                    or image.mode.startswith(("I", "F"))
                    or (image.format == "PNG" and _png_depth(path) != 8)
                ):
                    raise ValueError("图像须为 8 位 PNG、JPEG 或 BMP。")
                result = f"{image.width} × {image.height} · {image.mode}"
                image.verify()
                return result
        except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
            raise ValueError("图像无法解码，请检查格式和完整性。") from exc
    if kind == "audio":
        try:
            with wave.open(str(path), "rb") as wav:
                if (
                    (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16000)
                    or wav.getnframes() < 16000
                    or len(wav.readframes(16000)) != 32000
                ):
                    raise ValueError("音频需要至少 1 秒的 16 kHz、单声道 PCM16 WAV。")
                return f"{wav.getnframes() / 16000:.2f} 秒 · PCM16"
        except (OSError, EOFError, wave.Error) as exc:
            raise ValueError("无法读取 PCM16 WAV。") from exc
    try:
        # mmap checks the header against the file length without allocating the declared tensor.
        with path.open("rb") as stream:
            if stream.read(6) != b"\x93NUMPY":
                raise ValueError("需要单个 NPY 文件。")
        data = np.load(path, mmap_mode="r", allow_pickle=False)
        try:
            if (
                data.dtype.kind not in "buif"
                or data.nbytes > MAX_SAMPLE
                or not data.size
                or not data.ndim
            ):
                raise ValueError("需要非空数值张量。")
            if data.dtype.kind == "f" and not np.isfinite(data).all():
                raise ValueError("需要有限数值。")
            return f"{' × '.join(map(str, data.shape))} · {data.dtype}"
        finally:
            # Do not retain the Windows file mapping in an exception's traceback.
            del data
    except (OSError, ValueError, SyntaxError, OverflowError, EOFError) as exc:
        raise ValueError("需要单个有效的数值 NPY 张量，不支持非有限值、对象、压缩包或空数组。") from exc


def add_sample(folder, project, filename, stream, size):
    if len(project["info"]["inputs"]) != 1:
        raise ValueError("网页采集当前支持单输入。多输入校准请使用命令行的多列清单。")
    name = display_name(filename)
    suffix = Path(name).suffix.lower()
    kind = EXTENSIONS.get(suffix)
    if not kind:
        raise ValueError("请使用 JPG、PNG、BMP、NPY 或 WAV 样本。")
    rows = project["samples"]
    if rows and rows[0]["kind"] != kind:
        raise ValueError("同一项目请统一使用图像、NPY 张量或 WAV 音频。")
    if len(rows) >= MAX_SOURCES or sum(s["bytes"] for s in rows) + size > MAX_RAW:
        raise ValueError("每个项目最多 2048 份样本，源数据总计不超过 2 GiB。")
    sources = local(folder, "sources")
    with tempfile.TemporaryDirectory(dir=sources, prefix=".import-") as scratch:
        incoming = Path(scratch) / ("sample" + suffix)
        sha = receive(stream, size, incoming, MAX_SAMPLE)
        if any(s["sha256"] == sha for s in rows):
            return None
        row = {
            "id": new_id(),
            "name": name,
            "bytes": size,
            "sha256": sha,
            "suffix": suffix,
            "kind": kind,
            "detail": _properties(incoming, kind),
        }
        destination = local(sources, row["id"] + suffix, exists=False)
        os.replace(incoming, destination)
    rows.append(row)
    project.update(changed=now(), revision=project["revision"] + 1)
    return row


def create_project(projects, filename=None, stream=None, size=None, *, demo=False):
    if demo == "learning":
        from ..learning.demo import demo as build_demo

        raw, signals = build_demo()
        filename, stream, size = "三分支排序 · 量化学习.onnx", BytesIO(raw), len(raw)
    elif demo == "audio":
        from ..voice_demo import create_voice_demo

        with tempfile.TemporaryDirectory() as scratch:
            model = create_voice_demo(Path(scratch) / "signals")
            signals = [(w.name, w.read_bytes()) for w in sorted(model.parent.glob("*.wav"))]
            raw = model.read_bytes()
        filename, stream, size = "帧能量示例.onnx", BytesIO(raw), len(raw)
    elif demo:
        spatial = demo == "spatial"
        side = 512 if spatial else 32
        filename = "大张量复测 · 512 × 512.onnx" if spatial else "双输出示例.onnx"
        raw = make_model(branched=True, side=side).SerializeToString()
        stream, size = BytesIO(raw), len(raw)
    name = display_name(filename)
    if not name.lower().endswith(".onnx"):
        raise ValueError("请选择 .onnx 单文件模型。")
    uid = new_id()
    dest = projects / uid
    with directory(dest) as folder:
        model = folder / "model.onnx"
        sha = receive(stream, size, model, MAX_MODEL)
        try:
            info = inspect_model(model, graph_summary=True)
        except (ValueError, TypeError, RecursionError, IndexError, OverflowError) as exc:
            raise ValueError("无法解析 ONNX 计算图。请检查文件完整性与输入、输出声明。") from exc
        if not info["inputs"]:
            raise ValueError("模型没有输入。")
        for ports in (info["inputs"], info["outputs"]):
            if len({v["name"] for v in ports if v["name"].strip()}) != len(ports):
                raise ValueError("图输入或输出包含重名或空名称。请重新导出模型。")
        if info["external_data"]:
            raise ValueError("模型使用外部权重。请将权重与计算图一起导出为单文件 ONNX。")
        if info.get("adapted") or "partition" in info:
            raise ValueError("这份图需要配套的证明文件。请导入原始 ONNX 或通过 CLI 使用完整配方。")
        for child in ("jobs", "sources", "sets"):
            (folder / child).mkdir()
        project = {
            "schema_version": 1,
            "id": uid,
            "created": now(),
            "changed": now(),
            "name": Path(name).stem,
            "filename": name,
            "revision": 1,
            "bytes": size,
            "model_sha256": sha,
            "info": info,
            "samples": [],
            "demo": demo,
        }
        if demo in ("audio", "learning"):
            for source, payload in signals:
                add_sample(folder, project, source, BytesIO(payload), len(payload))
        elif demo:
            rng = np.random.default_rng(813030 if spatial else 2026)
            for i in range(32):
                image = Image.fromarray(rng.integers(0, 256, (side, side, 3), dtype=np.uint8))
                output = BytesIO()
                image.save(output, "PNG", compress_level=1 if spatial else -1)
                payload = output.getvalue()
                add_sample(
                    folder, project, f"{i if spatial else i + 1:02}.png", BytesIO(payload), len(payload)
                )
        atomic(folder / "project.json", project)
    return project


def remove_samples(folder, ids):
    project = state(folder)
    if (
        not isinstance(ids, list)
        or not ids
        or not all(isinstance(i, str) for i in ids)
        or len(ids) != len(set(ids))
    ):
        raise ValueError("请选择要移除的样本。")
    keys = set(ids)
    removed = [s for s in project["samples"] if s["id"] in keys]
    if len(removed) != len(ids):
        raise ValueError("样本清单已变化，请刷新。")
    paths = [local(folder, "sources", r["id"] + r["suffix"]) for r in removed]
    project["samples"] = [s for s in project["samples"] if s["id"] not in keys]
    project.update(changed=now(), revision=project["revision"] + 1)
    atomic(folder / "project.json", project)
    for path in paths:
        path.unlink()
    return project


def distribution(project):
    counts = Counter(row["detail"] for row in project["samples"])
    return {"kinds": len(counts), "top": counts.most_common(6)}
