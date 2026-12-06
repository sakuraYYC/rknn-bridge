import json
import tempfile
import unittest
from pathlib import Path

import onnx
from onnx import TensorProto, helper

from rknn_bridge.inspect_model import inspect_model


def tensor(name, shape, dtype=TensorProto.FLOAT):
    return helper.make_tensor_value_info(name, dtype, shape)


class InspectTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "sample.onnx"

    def inspect(self, nodes, inputs, outputs, **kwargs):
        graph = helper.make_graph(nodes, "sample", inputs, outputs, **kwargs)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        self.path.write_bytes(model.SerializeToString())
        return inspect_model(self.path)

    def test_dynamic_nhwc_and_initializer_filtering(self):
        weights = helper.make_tensor("w", TensorProto.FLOAT, [1, 3, 1, 1], [1, 1, 1])
        info = self.inspect(
            [helper.make_node("Transpose", ["image"], ["x"], perm=[0, 3, 1, 2]),
             helper.make_node("Conv", ["x", "w"], ["y"])],
            [tensor("w", [1, 3, 1, 1]), tensor("image", ["batch", None, 7, 3])],
            [tensor("y", ["batch", 1, None, 7])], initializer=[weights],
        )
        self.assertEqual(info["opsets"], {"ai.onnx": 13})
        self.assertFalse(info["external_data"])
        self.assertEqual(len(info["inputs"]), 1)
        image = info["inputs"][0]
        self.assertEqual(image["shape"], ["batch", None, 7, 3])
        self.assertEqual(image["layout"], "NHWC")
        self.assertEqual(info["outputs"][0]["dtype"], "float32")
        self.assertEqual(json.loads(json.dumps(info)), info)

    def test_multi_input_and_output(self):
        info = self.inspect(
            [helper.make_node("GlobalAveragePool", ["frame"], ["avg"]),
             helper.make_node("Identity", ["mask"], ["m"])],
            [tensor("frame", [1, 5, 9, 3]), tensor("mask", [1, 3, 9, 9], TensorProto.BOOL)],
            [tensor("avg", [1, 5, 1, 1]), tensor("m", [1, 3, 9, 9], TensorProto.BOOL)],
        )
        self.assertEqual([i["layout"] for i in info["inputs"]], ["NCHW", "unknown"])
        self.assertEqual([o["name"] for o in info["outputs"]], ["avg", "m"])

    def test_no_layout_inference_for_custom_op_weights_or_standalone_transpose(self):
        info = self.inspect(
            [helper.make_node("Conv", ["a", "w"], ["a1"], domain="vendor"),
             helper.make_node("Conv", ["a1", "w"], ["a2"]),
             helper.make_node("Transpose", ["t"], ["t1"], perm=[0, 3, 1, 2])],
            [tensor(name, [1, 3, 3, 3]) for name in ["a", "w", "t"]],
            [tensor("a2", [1, 1, 1, 1]), tensor("t1", [1, 3, 3, 3])],
        )
        self.assertTrue(all(i["layout"] == "unknown" for i in info["inputs"]))

    def test_conflicting_layout(self):
        info = self.inspect(
            [helper.make_node("GlobalMaxPool", ["x"], ["y"]),
             helper.make_node("Transpose", ["x"], ["z"], perm=[0, 3, 1, 2]),
             helper.make_node("GlobalMaxPool", ["z"], ["p"])],
            [tensor("x", [1, 3, 3, 3])], [tensor("y", [1, 3, 1, 1]), tensor("p", [1, 3, 1, 1])],
        )
        self.assertEqual(info["inputs"][0]["layout"], "unknown")

    def test_scalar_and_missing_rank(self):
        info = self.inspect(
            [helper.make_node("Add", ["scalar", "unknown"], ["y"])],
            [tensor("scalar", []), tensor("unknown", None)], [tensor("y", None)],
        )
        self.assertEqual([i["shape"] for i in info["inputs"]], [[], None])

    def test_external_weight_is_detected_without_reading_sidecar(self):
        weights = TensorProto(name="w", dims=[1], data_type=TensorProto.FLOAT,
                              data_location=TensorProto.EXTERNAL)
        weights.external_data.add(key="location", value="missing.bin")
        info = self.inspect([helper.make_node("Add", ["x", "w"], ["y"])],
                            [tensor("x", [1])], [tensor("y", [1])], initializer=[weights])
        self.assertTrue(info["external_data"])

    def test_bad_input(self):
        for content in [onnx.ModelProto().SerializeToString(), b"invalid protobuf"]:
            with self.subTest(content=content):
                self.path.write_bytes(content)
                with self.assertRaises(ValueError):
                    inspect_model(self.path)
