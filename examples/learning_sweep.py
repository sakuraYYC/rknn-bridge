"""Generate quantitative training evidence using actual Toolkit2 builds, no labels or test images.

Each seed makes one small ONNX graph and independent random inputs. These are
engineering probes, not application accuracy benchmarks. The paired results
are hidden from the model when forecasting the value of a new branch pair.
"""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from rknn_bridge.json_input import read_json
from rknn_bridge.plan import make_plan
from rknn_bridge.recipe import save_recipe, write_json_new
from rknn_bridge.study import decide, validate_study
from rknn_bridge.tuning import tune

FAMILIES = ("dense", "deep", "fork", "conv")


def generate(seed):
    """Choose widths and channels from the seed, never from the measured outcomes."""
    rng = np.random.default_rng(104729 + seed)
    family = FAMILIES[seed % len(FAMILIES)]
    width = int(rng.choice([16, 32, 48, 64, 96]))
    out = int(rng.choice([5, 8, 10, 16]))
    scale = 2 ** ((seed // len(FAMILIES)) % 7)
    shape = [1, 1, 8, 8]
    nodes, weights = [], []

    def param(name, values):
        weights.append(numpy_helper.from_array(values.astype(np.float32), name))
        return name

    def layer(op, inputs, output, **attrs):
        nodes.append(helper.make_node(op, inputs, [output], **attrs))
        return output

    def matrix(rows, cols):
        return rng.standard_normal((rows, cols)) / np.sqrt(cols)

    def hidden(name, x, w):
        y = layer("Gemm", [x, param(name + "_w", w)], name + "/proj", transB=1)
        return layer("Relu", [y], name + "/act")

    if family == "conv":
        width = int(rng.choice([8, 12, 16, 24]))
        first = matrix(width, 9).reshape(width, 1, 3, 3)
        last = matrix(out, width)
        first[0] *= scale
        last[:, 0] /= scale
        x = layer("Conv", ["image", param("kernels", first)], "stem/proj", kernel_shape=[3, 3])
        x = layer("Relu", [x], "stem/act")
        x = layer("GlobalAveragePool", [x], "body/mean")
        x = layer("Flatten", [x], "body/flat", axis=1)
    else:
        x = layer("Flatten", ["image"], "stem/flat", axis=1)
        first = matrix(width, 64)
        last = matrix(out, width)
        if family == "fork":
            other = matrix(width, 64)
            first[0] *= scale
            other[0] *= scale
            last[:, 0] /= scale
            a = hidden("stem", x, first)
            b = hidden("fork", x, other)
            x = layer("Add", [a, b], "body/sum")
        elif family == "deep":
            middle = matrix(width, width)
            if rng.integers(2):
                first[0] *= scale
                middle[:, 0] /= scale
            else:
                middle[0] *= scale
                last[:, 0] /= scale
            x = hidden("body", hidden("stem", x, first), middle)
        else:
            first[0] *= scale
            last[:, 0] /= scale
            x = hidden("stem", x, first)

    layer("Gemm", [x, param("out_w", last)], "scores", transB=1)
    graph = helper.make_graph(
        nodes, "quantization_probe", [helper.make_tensor_value_info("image", TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info("scores", TensorProto.FLOAT, [1, out])], weights,
    )
    model = helper.make_model(graph, ir_version=7, opset_imports=[helper.make_opsetid("", 11)])
    onnx.checker.check_model(model)
    samples = rng.uniform(-0.6, 1.0, (40, *shape)).astype(np.float32)
    return model, samples, {"seed": seed, "family": family, "width": width, "scale": scale, "outputs": out}


def measure(folder, seed, budget):
    folder.mkdir(parents=True)
    model, samples, recipe = generate(seed)
    onnx.save(model, str(folder / "probe.onnx"))
    write_json_new(folder / "probe.json", recipe)
    for name, rows in (("calibration", samples[:24]), ("validation", samples[24:])):
        paths = []
        for i, row in enumerate(rows):
            paths.append(f"{name}-{i}.npy")
            np.save(folder / paths[-1], row, allow_pickle=False)
        (folder / f"{name}.txt").write_text("\n".join(paths) + "\n", encoding="ascii", newline="\n")
    cal = folder / "calibration.txt"
    plan, _ = make_plan(folder / "probe.onnx", "rk3588", [], cal, mode="ptq")
    ptq = save_recipe(folder / "ptq.json", plan, cal)
    return tune(ptq, folder / "validation.txt", folder / "search", budget=budget,
                max_rmse=["scores=0.01"], max_fp16_groups=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--budget", type=int, default=16, help="Maximum builds per graph, including PTQ")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    if args.start < 0 or not 1 <= args.count <= 256 or not 2 <= args.budget <= 128:
        parser.error("Expected start >= 0, 1..256 probes and a 2..128 build budget.")
    for seed in range(args.start, args.start + args.count):
        folder = args.output / f"probe-{seed:04d}"
        if args.resume and (folder / "search/study.json").is_file():
            study = validate_study(read_json(folder / "search/study.json"))
            if read_json(folder / "probe.json") != generate(seed)[2] or study["budget"] != args.budget:
                raise ValueError("Stored probe settings differ from this run.")
        else:
            study = measure(folder, seed, args.budget)
        counts = decide(study)["coverage"]
        print(seed, FAMILIES[seed % len(FAMILIES)], len(study["groups"]), counts, flush=True)


if __name__ == "__main__":
    main()
