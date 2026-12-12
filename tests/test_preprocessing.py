import wave

import numpy as np
from onnx import helper, TensorProto, save
from PIL import Image
import pytest

from rknn_bridge.json_input import read_json
from rknn_bridge.preprocessing import (check_prepared, image_tensor, prepare_media, prepare_one,
                                       restore_boxes, validate_media)
from rknn_bridge.recipe import write_json_new
from rknn_bridge.voice_demo import SHAPE

PORT = {"name": "rgb", "shape": [1, 3, 8, 8], "layout": "NCHW", "dtype": "float32"}
SPEC = {"schema_version": 1, "kind": "image", "color": "BGR", "mode": "letterbox",
        "layout": "NCHW", "pad": 114, "scale": 1 / 255}


def test_letterbox_preserves_color_padding_rounding_and_clips_boxes(tmp_path):
    image = tmp_path / "rgb.png"
    Image.new("RGB", (5, 3), (255, 0, 10)).save(image)
    data, metadata = image_tensor(image, PORT, SPEC)
    assert data.shape == (1, 3, 8, 8) and data.flags.c_contiguous
    assert data.dtype == np.float32
    assert metadata == {"source_wh": [5, 3], "scaled_wh": [8, 5], "padding_ltrb": [0, 1, 0, 2],
                        "scale_xy": [1.6, 5 / 3]}
    np.testing.assert_allclose(data[0, :, 0, 1], [114 / 255] * 3)
    np.testing.assert_allclose(data[0, :, 1, 1], [10 / 255, 0, 1])
    boxes = restore_boxes([[-2., -1., 9., 9.], [0., 1., 4., 3.5]], metadata)
    np.testing.assert_allclose(boxes, [[0, 0, 5, 3], [0, 0, 2.5, 1.5]])
    with pytest.raises(ValueError):
        restore_boxes([[1, np.nan, 2, 3]], metadata)
    with pytest.raises(ValueError, match="exact"):
        image_tensor(image, PORT, {**SPEC, "mode": "exact"})


@pytest.mark.parametrize("bad", [{"color": "L"}, {"scale": 0}, {"pad": True}, {"scale": np.nan},
                                  {"layout": "NHWC"}, {"method": "unknown"}, {"schema_version": True}])
def test_contract_rejects_mismatches(bad):
    with pytest.raises(ValueError):
        validate_media({**SPEC, **bad}, PORT)


def test_batch_transforms_are_reusable_and_cannot_be_relabelled(tmp_path):
    x = helper.make_tensor_value_info("rgb", TensorProto.FLOAT, PORT["shape"])
    y = helper.make_tensor_value_info("out", TensorProto.FLOAT, PORT["shape"])
    graph = helper.make_graph([helper.make_node("Relu", ["rgb"], ["out"])], "vision", [x], [y])
    model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)])
    save(model, tmp_path / "vision.onnx")
    recipe = write_json_new(tmp_path / "recipe.json", dict(schema_version=1, model="vision.onnx", target="rk3588"))
    contract = write_json_new(tmp_path / "contract.json", SPEC)
    raw = [tmp_path / "first.png", tmp_path / "second.bmp"]
    for i, source in enumerate(raw):
        Image.new("RGB", (8, 2 + i), (10 * i, 0, 0)).save(source)
    root = tmp_path / "data"
    manifest = prepare_media(recipe, raw, contract, root)
    assert manifest.read_text().splitlines() == ["000001.npy", "000002.npy"]
    assert read_json(root / "transforms.json")[1]["transform"]["scaled_wh"] == [8, 3]
    rows = [[root / path] for path in manifest.read_text().splitlines()]
    check_prepared(SPEC, rows)
    with pytest.raises(ValueError, match="prepare-media"):
        check_prepared(SPEC, [[raw[0]]])
    with pytest.raises(ValueError, match="不匹配"):
        check_prepared({**SPEC, "color": "RGB"}, rows)
    new = tmp_path / "invalid"
    with pytest.raises(OSError):
        prepare_media(recipe, [raw[0], tmp_path / "missing.jpg"], contract, new)
    assert not new.exists()


def test_nhwc_grayscale_and_pcm_exact_frame(tmp_path):
    image = tmp_path / "l.png"
    Image.new("L", (2, 4), 45).save(image)
    port = dict(PORT, layout="NHWC", dtype="uint8", shape=[1, 4, 2, 1])
    values, transform = image_tensor(image, port, dict(SPEC, layout="NHWC", mode="exact", color="L", scale=1))
    assert values.dtype == np.uint8 and tuple(values.shape) == (1, 4, 2, 1)
    assert np.all(values == 45) and transform["scale_xy"] == [1, 1]

    audio = tmp_path / "voice.wav"
    with wave.open(str(audio), "wb") as wav:
        wav.setparams((1, 2, 16000, 16000, "NONE", ""))
        wav.writeframes(np.full(16000, -16384, dtype="<i2").tobytes())
    media = dict(schema_version=1, kind="pcm16", channels=1, samples=16000, sample_rate=16000)
    with pytest.raises(ValueError, match="冻结"):
        prepare_one(audio, tmp_path / "bad.npy", PORT)
    dest = tmp_path / "voice.npy"
    assert prepare_one(audio, dest, dict(PORT, shape=list(SHAPE)), media) == {}
    tensor = np.load(dest, allow_pickle=False)
    assert tensor.shape == SHAPE and np.all(tensor == -.5)
