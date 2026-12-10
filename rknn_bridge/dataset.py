"""Build a portable, single-input calibration set from local image files."""

import hashlib
import os
import random
import shutil
import time
import uuid
from pathlib import Path

from PIL import Image


_SUFFIXES = {".jpg", ".jpeg", ".jpe", ".jfif", ".png", ".bmp"}
_FORMATS = {"JPEG": ".jpg", "PNG": ".png", "BMP": ".bmp"}


def choose_images():
    """Select multiple images in a native dialog. An empty list means cancellation."""
    try:
        import tkinter as tk
        from tkinter.filedialog import askopenfilenames
    except ImportError as exc:
        raise ValueError("此 Python 环境缺少 Tk。请在命令行传入图片或目录。") from exc
    try:
        root = tk.Tk()
        try:
            root.withdraw()
            paths = askopenfilenames(
                parent=root, title="选择用于量化校准的图片（可多选）",
                filetypes=[("JPEG、PNG、BMP", "*.jpg *.jpeg *.jpe *.jfif *.png *.bmp"),
                           ("所有文件", "*")],
            )
            return [Path(path) for path in paths]
        finally:
            root.destroy()
    except tk.TclError as exc:
        raise ValueError("无法打开图形文件选择器。请在命令行传入图片或目录。") from exc


def _candidates(sources):
    paths = set()
    for source in sources:
        source = Path(source)
        if source.is_dir():
            paths.update(p.resolve() for p in source.rglob("*")
                         if p.suffix.lower() in _SUFFIXES and p.is_file())
        elif source.is_file():
            paths.add(source.resolve())
        else:
            raise ValueError(f"图片或目录不存在：{source}")
    if not paths:
        raise ValueError("没有找到可用的 JPEG、PNG 或 BMP 图片。")
    return sorted(paths, key=lambda p: p.as_posix())


def _check_image(path, source):
    try:
        with Image.open(path) as image:
            if image.format not in _FORMATS:
                raise ValueError(f"{source} 的实际格式为 {image.format}，需要 JPEG、PNG 或 BMP。")
            suffix = _FORMATS[image.format]
            image.verify()
        # verify() checks structure. load() forces decoding of the pixel data.
        with Image.open(path) as image:
            image.load()
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError(f"图片无法解码：{source}（{exc}）") from exc
    return suffix


def _publish(staging, destination):
    if os.name == "nt":
        # An open handle to a newly written child can briefly block a directory rename.
        for attempt in range(5):
            try:
                staging.rename(destination)
                return
            except PermissionError as exc:
                if os.path.lexists(destination):
                    raise FileExistsError(f"输出目录已存在：{destination}") from exc
                if exc.winerror not in (5, 32, 33) or attempt == 4:
                    raise
                time.sleep(0.025 * 2 ** attempt)
    # POSIX rename can overwrite an existing empty directory. Reserve the name first.
    destination.mkdir()
    try:
        staging.rename(destination)
    except OSError:
        destination.rmdir()
        raise


def _staging_path(parent):
    path = parent / (".rknn-dataset-" + uuid.uuid4().hex)
    if os.name != "nt":
        return path
    # The temporary name can exceed MAX_PATH even when all published paths fit.
    absolute = os.path.abspath(path)
    if absolute.startswith(("\\\\?\\", "\\\\.\\")):
        return Path(absolute)
    if absolute.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + absolute[2:])
    return Path("\\\\?\\" + absolute)


def create_dataset(sources, output_dir, *, limit=None, seed=0, validation_count=0):
    """Return dataset.txt and optionally write a disjoint validation.txt beside it."""
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("抽样上限必须是正整数。")
    if type(validation_count) is not int or validation_count < 0:
        raise ValueError("验证集图片数量必须是非负整数。")
    destination = Path(output_dir).absolute()
    if os.path.lexists(destination):
        raise FileExistsError(f"输出目录已存在，请指定新目录：{destination}")
    if isinstance(sources, (str, os.PathLike)):
        sources = [sources]
    paths = _candidates(sources)
    if validation_count or (limit is not None and limit < len(paths)):
        random.Random(seed).shuffle(paths)

    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = _staging_path(destination.parent)
    staging.mkdir()
    try:
        (staging / "images").mkdir()
        temp_image = staging / "candidate"
        seen = set()
        entries = []
        for source in paths:
            digest = hashlib.sha256()
            with source.open("rb") as src, temp_image.open("wb") as dst:
                while block := src.read(1024 * 1024):
                    dst.write(block)
                    digest.update(block)
            if digest.digest() in seen:
                temp_image.unlink()
                continue
            suffix = _check_image(temp_image, source)
            name = f"images/{len(entries) + 1:08d}{suffix}"
            temp_image.rename(staging / name)
            entries.append(name)
            seen.add(digest.digest())
            if limit is not None and len(entries) == limit + validation_count:
                break
        if len(entries) <= validation_count:
            raise ValueError(f"只有 {len(entries)} 张不同图片，预留 {validation_count} 张用于验证后，"
                             "还需要至少一张用于校准。")
        calibration = entries[validation_count:]
        (staging / "dataset.txt").write_text("\n".join(calibration) + "\n", encoding="ascii", newline="\n")
        if validation_count:
            validation = entries[:validation_count]
            (staging / "validation.txt").write_text("\n".join(validation) + "\n", encoding="ascii", newline="\n")
        _publish(staging, destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return destination / "dataset.txt"
