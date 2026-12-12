"""Small exported LayerNorm graph, reproducible without downloading weights."""

import argparse
from pathlib import Path

import numpy as np
from onnx import TensorProto, helper, numpy_helper

from rknn_bridge.recipe import write_json_new


def make_demo(path, *, softsign=False, fresh_holdout=False):
    path.mkdir(parents=True)
    rng = np.random.default_rng(2026)
    shape = [1, 1, 8, 8]
    norm = helper.make_node("LayerNormalization", ["image", "scale", "bias"], ["middle" if softsign else "scores"],
                            name="encoder/norm", axis=-1, epsilon=1e-5)
    nodes = [norm]
    if softsign:
        nodes.append(helper.make_node("Softsign", ["middle"], ["scores"], name="head/softsign"))
    graph = helper.make_graph(nodes, "layer_norm",
                              [helper.make_tensor_value_info("image", TensorProto.FLOAT, shape)],
                              [helper.make_tensor_value_info("scores", TensorProto.FLOAT, shape)],
                              [numpy_helper.from_array(np.linspace(.5, 1, 8, dtype=np.float32), "scale"),
                               numpy_helper.from_array(np.zeros(8, np.float32), "bias")])
    net = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    (path / "model.onnx").write_bytes(net.SerializeToString())
    for part, count in (("cal", 16), ("validation", 8), ("holdout", 32 if fresh_holdout else 8)):
        if part == "holdout" and fresh_holdout:
            # Only open this independent set after the rewrite was selected.
            rng = np.random.default_rng(20261212)
        names = []
        for i in range(count):
            names.append(f"{part}-{i}.npy")
            np.save(path / names[-1], rng.normal(size=shape).astype(np.float32))
        (path / f"{part}.txt").write_text("\n".join(names) + "\n", encoding="ascii")
    return write_json_new(path / "ptq.json", dict(schema_version=1, model="model.onnx",
                          dataset="cal.txt", target="rk3588", quant_mode="ptq"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--softsign", action="store_true", help="Add a Toolkit2 CPU fallback node to trigger adapt")
    parser.add_argument("--fresh-holdout", action="store_true", help="Use 32 independent post-fix samples")
    args = parser.parse_args()
    print(make_demo(args.directory, softsign=args.softsign, fresh_holdout=args.fresh_holdout))
