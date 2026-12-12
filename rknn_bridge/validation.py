"""Prepare validation samples in their original ONNX axis order and element type."""

import hashlib
import shutil
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image


def _image_tensor(path, tensor, dtype, resize):
    shape = tensor["shape"]
    layout = tensor["layout"]
    if shape is None or len(shape) != 4 or shape[0] != 1 or layout not in ("NCHW", "NHWC"):
        raise ValueError("图片输入需要已知 NCHW/NHWC 布局、四维形状且 batch=1。其他输入请提供 .npy。")
    channels, height, width = shape[1:] if layout == "NCHW" else (shape[3], shape[1], shape[2])
    if channels not in (1, 3):
        raise ValueError(f"图片输入只支持 1 或 3 个通道；当前为 {channels}。请提供 .npy。")
    with path.open("rb") as stream, Image.open(stream) as source:
        if source.format not in {"JPEG", "PNG", "BMP"}:
            raise ValueError(f"验证图片需要 JPEG、PNG 或 BMP；当前为 {source.format}。")
        if source.format == "PNG":
            # IHDR records bit depth at byte 24. Pillow reports RGB mode even for
            # 16-bit truecolor PNGs, whose decoded RGB samples are only 8-bit.
            position = stream.tell()
            stream.seek(24)
            bit_depth = stream.read(1)
            stream.seek(position)
            if bit_depth == b"\x10":
                raise ValueError("16 位 PNG 会在图像转换中丢失精度。请按模型轴序提供保留原始数值的 .npy。")
        if source.size != (width, height) and not resize:
            raise ValueError(f"图片宽高为 {source.size}，模型需要 {(width, height)}。"
                             "请按部署流程准备图片，或显式选择拉伸缩放。")
        image = source.convert("RGB" if channels == 3 else "L")
        if image.size != (width, height):
            image = image.resize((width, height), Image.Resampling.BILINEAR)
        pixels = np.asarray(image)
    # Images supply 0..255 pixel values. Reject casts which would wrap or lose information.
    if dtype.kind == "b" or (dtype.kind in "iu" and pixels.max() > np.iinfo(dtype).max):
        raise ValueError(f"原始像素无法无损表示为 {dtype}，请提供已准备好的 .npy。")
    if channels == 1:
        pixels = pixels[:, :, np.newaxis]
    if layout == "NCHW":
        pixels = pixels.transpose(2, 0, 1)
    return pixels[np.newaxis].astype(dtype, copy=False)


def _read_tensor(path, tensor, resize):
    try:
        dtype = np.dtype(tensor["dtype"])
    except (ValueError, TypeError) as exc:
        raise ValueError(f"验证暂不支持输入类型 {tensor['dtype']}。") from exc
    if dtype.kind not in "buif":
        raise ValueError(f"验证暂不支持输入类型 {dtype}。")
    if path.suffix.lower() == ".npy":
        with path.open("rb") as stream:
            array = np.load(stream, allow_pickle=False)
            if not isinstance(array, np.ndarray):
                array.close()
                raise ValueError("需要单个 NPY 数组。")
        if array.dtype != dtype:
            raise ValueError(f"NPY 数据类型为 {array.dtype}，模型要求 {dtype}。")
    else:
        array = _image_tensor(path, tensor, dtype, resize)
    if array.shape != tuple(tensor["shape"]):
        raise ValueError(f"输入形状为 {array.shape}，模型要求 {tuple(tensor['shape'])}。")
    if dtype.kind == "f" and not np.isfinite(array).all():
        raise ValueError("验证输入中包含 NaN 或无穷值。")
    return array if array.flags.c_contiguous else np.ascontiguousarray(array)


def tensor_keys(rows, inputs, resize, *, prepared=False):
    """Hash each ordered group of raw C-order values under the fixed input spec.

    Re-encoding a PNG, changing its filename or using an NPY header must not
    turn a calibration sample into independent validation data.
    """
    keys = []
    for i, row in enumerate(rows, 1):
        key = hashlib.sha256()
        for path, spec in zip(row, inputs, strict=True):
            try:
                array = (np.load(path, mmap_mode="r", allow_pickle=False) if prepared
                         else _read_tensor(path, spec, resize))
            except (ValueError, EOFError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
                raise ValueError(f"样本 {i} 无法按模型输入约定读取：{exc}") from exc
            key.update(memoryview(array).cast("B"))
        keys.append(key.digest())
    return tuple(keys)


def prepare_validation(plan, rows, directory, resize=False):
    """Write raw, unnormalized arrays under directory, returning absolute paths per sample."""
    if not rows:
        raise ValueError("验证清单为空。")
    directory = Path(directory).absolute()
    directory.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix="validation-", dir=directory))
    inputs = plan["inputs"]
    prepared = []
    try:
        for index, row in enumerate(rows, 1):
            if len(row) != len(inputs):
                raise ValueError(f"验证清单第 {index} 行需要按模型输入顺序提供 {len(inputs)} 个文件。")
            paths = []
            for column, (source, tensor) in enumerate(zip(row, inputs, strict=True), 1):
                try:
                    array = _read_tensor(Path(source), tensor, resize)
                except (ValueError, OSError, EOFError, SyntaxError, Image.DecompressionBombError) as exc:
                    raise ValueError(f"验证样本 {index}，输入 {tensor['name']}，文件 {source}：{exc}") from exc
                out = staging / f"{index:08d}-{column:03d}.npy"
                np.save(out, array, allow_pickle=False)
                paths.append(out)
            prepared.append(paths)
    except BaseException:
        shutil.rmtree(staging)
        raise
    return prepared
