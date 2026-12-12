"""Small portable models for compiler and precision-search demonstrations."""

from pathlib import Path
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper
from PIL import Image

from .dataset import _publish, create_dataset
from .plan import make_plan
from .recipe import save_recipe


def make_model(branched=False, *, side=32):
    # A 1x1 convolution produces a grayscale plane, followed by a ReLU.
    if type(side) is not int or side < 3:
        raise ValueError("图像边长需要至少 3 个像素。")
    image = helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, side, side])
    gray = "luma/gray" if branched else "gray"
    result_name = "luma/result" if branched else "result"
    result = helper.make_tensor_value_info(result_name, TensorProto.FLOAT, [1, 1, side, side])
    weights = helper.make_tensor("weights", TensorProto.FLOAT, [1, 3, 1, 1], [0.299, 0.587, 0.114])
    nodes = [helper.make_node("Conv", ["image", "weights"], [gray], kernel_shape=[1, 1]),
             helper.make_node("Relu", [gray], [result_name])]
    outputs, initializers = [result], [weights]
    if branched:
        edge_weights = [0, -1, 0, -1, 4, -1, 0, -1, 0] * 3
        initializers.append(helper.make_tensor("edge_filter", TensorProto.FLOAT, [1, 3, 3, 3], edge_weights))
        nodes.append(helper.make_node("Conv", ["image", "edge_filter"], ["edges"],
                                      name="edge_head", kernel_shape=[3, 3]))
        outputs.append(helper.make_tensor_value_info("edges", TensorProto.FLOAT, [1, 1, side - 2, side - 2]))
    graph = helper.make_graph(nodes, "rknn_bridge_demo", [image], outputs, initializer=initializers)
    model = helper.make_model(graph, ir_version=7, opset_imports=[helper.make_opsetid("", 11)])
    onnx.checker.check_model(model)
    return model


def create_tune_demo(directory):
    """Reproduce the bundled study inputs; no network or third-party dataset."""
    destination = Path(directory).absolute()
    if destination.exists():
        raise FileExistsError(f"请选择新的演示目录：{destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".rknn-demo-") as temp:
        root = Path(temp)
        model = root / "heads.onnx"
        model.write_bytes(make_model(branched=True).SerializeToString())
        with tempfile.TemporaryDirectory() as images:
            rng = np.random.default_rng(2026)
            for i in range(32):
                pixels = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
                Image.fromarray(pixels).save(Path(images) / f"{i:02d}.png")
            dataset = create_dataset(images, root / "splits", limit=16, validation_count=8,
                                     holdout_count=8, seed=82, dedup="pixels")
        plan, _ = make_plan(model, "rk3588", [], dataset, mode="ptq")
        save_recipe(root / "ptq.json", plan, dataset)
        _publish(root, destination)
    return destination
