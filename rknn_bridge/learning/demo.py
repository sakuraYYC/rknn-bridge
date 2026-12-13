"""Self-contained three-group smoke model for a fixed six-compile Studio budget."""

from io import BytesIO

import numpy as np
from onnx import TensorProto, checker, helper, numpy_helper


def demo():
    rng = np.random.default_rng(48271)
    first = rng.standard_normal((32, 64)).astype(np.float32) / 8
    last = rng.standard_normal((8, 32)).astype(np.float32) / np.float32(np.sqrt(32))
    # A fixed, compensated hidden-channel imbalance. These outputs have no class labels.
    first[0] *= 8
    last[:, 0] /= 8
    nodes = [
        helper.make_node("Flatten", ["image"], ["stem/flat"], axis=1),
        helper.make_node("Gemm", ["stem/flat", "first"], ["stem/proj"], transB=1),
        helper.make_node("Relu", ["stem/proj"], ["stem/act"]),
        helper.make_node("Gemm", ["stem/act", "last"], ["scores"], transB=1),
    ]
    graph = helper.make_graph(
        nodes,
        "ranking_demo",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 1, 8, 8])],
        [helper.make_tensor_value_info("scores", TensorProto.FLOAT, [1, 8])],
        [numpy_helper.from_array(first, "first"), numpy_helper.from_array(last, "last")],
    )
    model = helper.make_model(graph, ir_version=7, opset_imports=[helper.make_opsetid("", 11)])
    checker.check_model(model)
    samples = []
    for i, row in enumerate(rng.uniform(-0.6, 1.0, (48, 1, 1, 8, 8)).astype(np.float32)):
        stream = BytesIO()
        np.save(stream, row, allow_pickle=False)
        samples.append((f"sample-{i + 1:02}.npy", stream.getvalue()))
    return model.SerializeToString(), samples
