"""Create a small, deterministic ONNX model for an RKNN Bridge smoke test."""

import argparse
from pathlib import Path

import onnx
from onnx import TensorProto, helper


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path, default=Path("demo.onnx"))
    parser.add_argument("--branched", action="store_true", help="Add a second head for selective quantization.")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    # A 1x1 convolution produces a grayscale plane, followed by a ReLU.
    image = helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, 32, 32])
    gray = "luma/gray" if args.branched else "gray"
    result_name = "luma/result" if args.branched else "result"
    result = helper.make_tensor_value_info(result_name, TensorProto.FLOAT, [1, 1, 32, 32])
    weights = helper.make_tensor("weights", TensorProto.FLOAT, [1, 3, 1, 1], [0.299, 0.587, 0.114])
    nodes = [helper.make_node("Conv", ["image", "weights"], [gray], kernel_shape=[1, 1]),
             helper.make_node("Relu", [gray], [result_name])]
    outputs, initializers = [result], [weights]
    if args.branched:
        edge_weights = [0, -1, 0, -1, 4, -1, 0, -1, 0] * 3
        initializers.append(helper.make_tensor("edge_filter", TensorProto.FLOAT, [1, 3, 3, 3], edge_weights))
        nodes.append(helper.make_node("Conv", ["image", "edge_filter"], ["edges"],
                                      name="edge_head", kernel_shape=[3, 3]))
        outputs.append(helper.make_tensor_value_info("edges", TensorProto.FLOAT, [1, 1, 30, 30]))
    graph = helper.make_graph(nodes, "rknn_bridge_demo", [image], outputs, initializer=initializers)
    model = helper.make_model(graph, ir_version=7, opset_imports=[helper.make_opsetid("", 11)])
    onnx.checker.check_model(model)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("xb") as output:
        output.write(model.SerializeToString())
    print(args.output)


if __name__ == "__main__":
    main()
