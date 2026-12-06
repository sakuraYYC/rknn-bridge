"""Run inside the Toolkit2 image. Compare a compiled NHWC graph with ONNX."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
from onnx import TensorProto, helper
from onnx.reference import ReferenceEvaluator
from rknn.api import RKNN


def main():
    shape = [1, 5, 7, 3]
    image = helper.make_tensor_value_info("image", TensorProto.FLOAT, shape)
    result = helper.make_tensor_value_info("result", TensorProto.FLOAT, [1, 2, 5, 7])
    weights = helper.make_tensor("w", TensorProto.FLOAT, [2, 3, 1, 1],
                                 [0.5, -0.25, 0.125, -0.125, 0.5, -0.25])
    bias = helper.make_tensor("b", TensorProto.FLOAT, [2], [0.125, 0.25])
    graph = helper.make_graph(
        [helper.make_node("Transpose", ["image"], ["chw"], perm=[0, 3, 1, 2]),
         helper.make_node("Conv", ["chw", "w", "b"], ["linear"], kernel_shape=[1, 1]),
         helper.make_node("Relu", ["linear"], ["result"])],
        "nhwc", [image], [result], initializer=[weights, bias],
    )
    model = helper.make_model(graph, ir_version=7, opset_imports=[helper.make_opsetid("", 11)])
    onnx.checker.check_model(model)
    values = np.random.default_rng(20261205).integers(-32, 33, size=shape).astype(np.float32) / 8
    expected, = ReferenceEvaluator(model).run(None, {"image": values})
    with TemporaryDirectory() as temp:
        path = Path(temp) / "nhwc.onnx"
        onnx.save(model, path)
        sdk = RKNN()
        try:
            assert sdk.config(target_platform="rk3588") == 0
            assert sdk.load_onnx(model=str(path)) == 0
            assert sdk.build(do_quantization=False) == 0
            assert sdk.init_runtime() == 0
            # The SDK's NCHW flag preserves raw ONNX axis order for this graph.
            observed, = sdk.inference(inputs=[values], data_format=["nchw"])
        finally:
            sdk.release()
    assert observed.shape == expected.shape
    np.testing.assert_allclose(observed, expected, rtol=2e-3, atol=2e-3)
    print(f"{observed.size} outputs compared. Max absolute error {np.abs(observed - expected).max()}")


if __name__ == "__main__":
    main()
