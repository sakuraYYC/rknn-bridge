"""Compare four equivalent Softsign expressions on fixed validation inputs."""

import argparse
from pathlib import Path
import subprocess
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper
import onnxruntime as ort

from rknn_bridge.board import probe
from rknn_bridge.fingerprints import file_digest
from rknn_bridge.graph_patch import RULES, rewrite
from rknn_bridge.json_input import read_json
from rknn_bridge.recipe import write_json_new

METHODS = ("submax", "abs", "negmax", "mulmax")


def variant(source, method):
    """Diagnostic controls only. Production adapt always emits the Abs variant."""
    if method not in METHODS:
        raise ValueError("Unknown Softsign control")
    model, _ = rewrite(onnx.load(source), RULES)
    graph = model.graph
    if method != "abs":
        index = next(i for i, node in enumerate(graph.node) if node.name == "bridge_patch_1/abs")
        node = graph.node[index]
        x = node.input[0]
        kind, inputs = {"submax": ("Sub", ["bridge_patch_1/zero", x]), "negmax": ("Neg", [x]),
                        "mulmax": ("Mul", ["negOne", x])}[method]
        if method == "submax":
            graph.initializer.insert(len(graph.initializer) - 1, numpy_helper.from_array(
                np.array(0., np.float32), inputs[0]))
        elif method == "mulmax":
            graph.initializer.append(numpy_helper.from_array(np.array(-1., np.float32), inputs[0]))
        negative = "bridge_patch_1/neg_out"
        node.op_type = "Max"
        node.input.append(negative)
        graph.node.insert(index, helper.make_node(kind, inputs, [negative], name="bridge_patch_1/neg"))
    onnx.checker.check_model(model)
    return model


def prepare(root, run):
    from examples.layernorm_demo import make_demo

    source = root / "source"
    make_demo(source, softsign=True)
    for method in METHODS:
        folder = root / method
        folder.mkdir()
        onnx.save(variant(source / "model.onnx", method), folder / "model.onnx")
        recipe = write_json_new(folder / "ptq.json", dict(schema_version=1, model="model.onnx",
                                target="rk3588", dataset="../source/cal.txt", quant_mode="ptq"))
        if run:
            report = folder / "report.json"
            subprocess.run([sys.executable, "-m", "rknn_bridge", "evaluate", str(recipe),
                            "--original-onnx", str(source / "model.onnx"), "--validation",
                            str(source / "validation.txt"), "--export-artifacts", str(folder / "bin"),
                            "-o", str(report)], check=True)
            probe(recipe, source / "validation.txt", folder / "probe", list(range(1, 9)),
                  report=report, fallback_layout="NCHW")


def rmse(values):
    return float(np.sqrt(np.mean(np.square(values, dtype=np.float64))))


def compare(root, source):
    """Bind raw device scores to the PC artifact, probe, inputs and reference."""
    ref = ort.InferenceSession(str(source / "model.onnx"), providers=["CPUExecutionProvider"])
    inputs = [np.load(source / name, allow_pickle=False) for name in
              (source / "validation.txt").read_text(encoding="ascii").splitlines()]
    if len(inputs) != 8:
        raise ValueError("Expected all eight validation inputs")
    scores = np.concatenate([ref.run(None, {"image": x})[0].flatten() for x in inputs])
    result, vectors = [], {"reference": scores}
    for method in METHODS:
        folder = root / method
        report = read_json(folder / "report.json")
        path = folder / "probe/probe.json"
        plan = read_json(path)
        log = read_json(folder / "runtime.json")
        model = folder / "model.onnx"
        if (log["kind"] != "runtime" or log["probe_sha256"] != file_digest(path)
                or log["artifact_sha256"] != file_digest(folder / "bin/candidate.rknn")
                or log["artifact_sha256"] != report["candidate"]["artifact_sha256"]
                or plan["validation_tensors_sha256"] != report["validation_tensors_sha256"]
                or plan["model_sha256"] != file_digest(model) or report["model_sha256"] != plan["model_sha256"]
                or report["drift"]["original_sha256"] != file_digest(source / "model.onnx")
                or onnx.load(model) != variant(source / "model.onnx", method)):
            raise ValueError(f"{method} artifact, model or probe mismatch")
        outputs = []
        for i, (expected, row, actual) in enumerate(zip(inputs, plan["samples"], log["samples"], strict=True), 1):
            raw = path.parent / f"s{i}-i0.bin"
            values = np.asarray(actual["outputs"][0]["values"], dtype=np.float64)
            if (row["sample"] != i or actual["sample"] != i or len(actual["outputs"]) != 1
                    or row["inputs"] != [{"file": raw.name, "sha256": file_digest(raw)}]
                    or raw.read_bytes() != expected.astype("<f4").tobytes()
                    or values.shape != (64,) or not np.isfinite(values).all()
                    or actual["outputs"][0]["argmax"] != int(values.argmax())):
                raise ValueError(f"{method} input/output mismatch for sample {i}")
            outputs.append(values)
        vectors[method] = np.concatenate(outputs)
        delta = vectors[method] - scores
        result.append({"method": method, "samples": len(outputs), "elements": len(delta),
                       "negative": int((scores < 0).sum()), "positive_or_zero": int((scores >= 0).sum()),
                       "rmse": rmse(delta), "negative_rmse": rmse(delta[scores < 0]),
                       "nonnegative_rmse": rmse(delta[scores >= 0]),
                       "pc_rmse": report["drift"]["end_to_end"][0]["rmse"],
                       "preflight_max_abs": report["drift"]["preflight"]["max_abs_error"],
                       "artifact_sha256": log["artifact_sha256"], "model_sha256": plan["model_sha256"],
                       "validation_sha256": plan["validation_tensors_sha256"],
                       "runtime_sha256": file_digest(folder / "runtime.json")})
    return result, vectors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--run", action="store_true", help="Compile the four diagnostic controls with Toolkit2")
    action.add_argument("--compare", action="store_true", help="Use returned runtime.json files")
    args = parser.parse_args()
    if args.compare:
        rows, _ = compare(args.directory, args.directory / "source")
        for r in rows:
            print(f"{r['method']:8s} PC {r['pc_rmse']:.7f}   RK3588 {r['rmse']:.7f}   "
                  f"negative {r['negative_rmse']:.7f}   nonnegative {r['nonnegative_rmse']:.7f}")
        print(write_json_new(args.directory / "comparison.json", rows))
    else:
        prepare(args.directory, args.run)
