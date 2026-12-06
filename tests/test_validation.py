import numpy as np
import pytest
from PIL import Image

from rknn_bridge.validation import prepare_validation


def input_info(shape, layout="unknown", dtype="float32", name="image"):
    return {"name": name, "shape": shape, "layout": layout, "dtype": dtype}


@pytest.mark.parametrize("layout", ["NCHW", "NHWC"])
def test_rgb_pixels_follow_source_axes_without_preprocessing(tmp_path, layout):
    rgb = np.arange(3 * 5 * 3, dtype=np.uint8).reshape(3, 5, 3)
    rgb[0, 1, :] = [250, 118, 91]
    path = tmp_path / "样本 一.png"
    Image.fromarray(rgb).save(path)
    expected = (rgb.transpose(2, 0, 1) if layout == "NCHW" else rgb)[None, ...]
    plan = {"inputs": [input_info(list(expected.shape), layout)],
            "mean_values": [[10, 20, 30]], "std_values": [[2, 3, 4]]}
    row, = prepare_validation(plan, [[path]], tmp_path / "validation")
    actual = np.load(row[0])
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == np.float32 and actual.flags.c_contiguous


def test_grayscale_resize_is_explicit(tmp_path):
    image = Image.new("RGB", (7, 11), color=(51, 102, 153))
    path = tmp_path / "photo.bmp"
    image.save(path)
    plan = {"inputs": [input_info([1, 1, 3, 5], layout="NCHW", dtype="uint8")]}
    with pytest.raises(ValueError, match="图片宽高"):
        prepare_validation(plan, [[path]], tmp_path / "stage")
    row, = prepare_validation(plan, [[path]], tmp_path / "stage", resize=True)
    result = np.load(row[0])
    assert result.shape == (1, 1, 3, 5)
    assert np.all(result == image.convert("L").getpixel((0, 0)))


@pytest.mark.parametrize("tensor", [
    input_info([1, 3, 2, 2]), input_info([2, 3, 2, 2], "NCHW"),
    input_info([1, 2, 2, 2], "NHWC"), input_info([1, 3, 2, 2], "NCHW", "int8"),
])
def test_reject_ambiguous_and_lossy_image_inputs(tmp_path, tensor):
    path = tmp_path / "photo.png"
    Image.new("RGB", (2, 2), color=(255, 0, 0)).save(path)
    with pytest.raises(ValueError, match="验证样本 1"):
        prepare_validation({"inputs": [tensor]}, [[path]], tmp_path / "stage")
    assert list((tmp_path / "stage").iterdir()) == []


def test_named_multi_input_npys(tmp_path):
    types = [input_info([2, 3]), input_info([2], dtype="int64", name="position")]
    x = np.arange(6, dtype=np.float32).reshape(2, 3)
    y = np.array([3, 5], dtype=np.int64)
    files = [tmp_path / "x.npy", tmp_path / "y.npy"]
    np.save(files[0], x)
    np.save(files[1], y)
    row, = prepare_validation({"inputs": types}, [files], tmp_path / "stage")
    np.testing.assert_array_equal(np.load(row[0]), x)
    np.testing.assert_array_equal(np.load(row[1]), y)
    assert np.load(row[1]).dtype == np.int64
    with pytest.raises(ValueError, match="2 个文件"):
        prepare_validation({"inputs": types}, [[files[0]]], tmp_path / "stage")


@pytest.mark.parametrize("array,reason", [
    (np.array([1], np.int64), "数据类型"),
    (np.array([[1]], np.float32), "输入形状"),
    (np.array([np.nan], np.float32), "NaN"),
    (np.array([np.inf], np.float32), "无穷"),
    (np.array([{}], dtype=object), "allow_pickle"),
])
def test_invalid_npy_validation_cleans_up_sample(tmp_path, array, reason):
    good, bad = tmp_path / "ok.npy", tmp_path / "bad.npy"
    np.save(good, np.zeros(1, dtype=np.float32))
    np.save(bad, array)
    with pytest.raises(ValueError, match=reason):
        prepare_validation({"inputs": [input_info([1])]}, [[good], [bad]], tmp_path / "stage")
    assert not list((tmp_path / "stage").iterdir())
