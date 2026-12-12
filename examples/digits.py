"""Build a small labelled classifier benchmark from scikit-learn's bundled digits.

Alpaydin and Kaynak, Optical Recognition of Handwritten Digits (UCI, 1998).
Only user-generated files contain samples. The repository distributes no images.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from sklearn.datasets import load_digits

from rknn_bridge.assessment import assess
from rknn_bridge.lab_report import summarize_report
from rknn_bridge.plan import make_plan
from rknn_bridge.recipe import save_recipe, write_json_new
from rknn_bridge.runner import convert
from rknn_bridge.tuning import tune


def fit(x, y, rng, scale):
    # Fixed random nonlinear features and a ridge least-squares classifier.
    # Solve once on the training split. No fitting on calibration/test labels.
    w1 = rng.standard_normal((64, 128)) / 8
    hidden = np.maximum(0, x @ w1)
    w2 = np.linalg.solve(hidden.T @ hidden + 0.1 * np.eye(128), hidden.T @ np.eye(10)[y])
    # Optional controlled stress test. Positive homogeneity of ReLU preserves
    # the reference function while increasing the range of one hidden channel.
    index = np.argmax(hidden.max(axis=0))
    w1[:, index] *= scale
    w2[index, :] /= scale
    return w1, w2


def build_model(weights):
    nodes = [
        helper.make_node("Flatten", ["image"], ["encoder/flat"], axis=1),
        helper.make_node("Gemm", ["encoder/flat", "w1"], ["encoder/features"], transB=1),
        helper.make_node("Relu", ["encoder/features"], ["encoder/hidden"]),
        helper.make_node("Gemm", ["encoder/hidden", "w2"], ["logits"], transB=1),
    ]
    graph = helper.make_graph(
        nodes, "digits", [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 1, 8, 8])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 10])],
        [numpy_helper.from_array(w.T.astype(np.float32), name) for name, w in zip(("w1", "w2"), weights, strict=True)],
    )
    model = helper.make_model(graph, ir_version=7, opset_imports=[helper.make_opsetid("", 11)])
    onnx.checker.check_model(model)
    return model


def compare_sdk(folder, scale, search, test):
    """Measure the SDK's default auto_hybrid independently after search has frozen."""
    dataset = folder / "dataset.txt"
    plan, rows = make_plan(folder / "digits.onnx", "rk3588", [], dataset, mode="auto-hybrid")
    recipe = save_recipe(folder / "sdk-auto.json", plan, dataset)
    artifact = convert(plan, rows, folder / "sdk-auto.rknn")
    validation = assess(recipe, folder / "validation.txt")
    auto = assess(recipe, folder / "test.txt", against=folder / "ptq.json", class_labels=folder / "labels.json")
    write_json_new(folder / "sdk-validation.json", validation)
    write_json_new(folder / "sdk-test.json", auto)
    if (validation["validation_tensors_sha256"] != search["splits"]["validation"]["sha256"]
            or any(report["model_sha256"] != search["model_sha256"] for report in (auto, validation, test) if report)
            or validation["candidate"]["validation_rows_matching_calibration_tensors"] != 0
            or validation["candidate"]["calibration_content_sha256"] != search["splits"]["calibration"]["sha256"]):
        raise ValueError("The validation model or calibration split changed")
    if test and (auto["validation_tensors_sha256"] != test["validation_tensors_sha256"]
                 or any(auto["classification"][k] != test["classification"][k]
                        for k in ("truth", "reference", "baseline"))
                 or auto["baseline"]["outputs"][0]["rmse"] != test["baseline"]["outputs"][0]["rmse"]):
        raise ValueError("Model, test inputs, labels or baseline predictions changed during comparison")
    final = search["confirmation"]
    summary = {
        "schema_version": 1, "scale": scale, "seed": 2026, "target": search["target"],
        "sdk_version": search["sdk_version"], "backend": auto["backend"], "model_sha256": search["model_sha256"],
        "test_sha256": auto["validation_tensors_sha256"], "test_rows": auto["candidate"]["samples"],
        "budget": search["budget"], "attempts_with_confirmation": len(search["trials"]) + int(final is not None),
        "selected": search["decision"]["recommended"], "holdout_rmse": final["holdout"]["logits"] if final else None,
        "status": search["decision"]["status"], "strategy": search["strategy"],
        "onnx_correct": auto["classification"]["correct"]["reference"], "methods": {},
    }
    methods = [
        ("ptq", auto, "baseline", search["trials"][0]["bytes"], search["trials"][0]["rmse"]["logits"]),
        ("auto-hybrid", auto, "candidate", artifact.stat().st_size, validation["candidate"]["outputs"][0]["rmse"]),
    ]
    if test:
        methods.append(("tune", test, "candidate", final["bytes"], final["validation"]["logits"]))
    for name, report, method, size, rmse in methods:
        run = report[method]
        if (run["validation_rows_matching_calibration_tensors"] != 0
                or run["calibration_content_sha256"] != search["splits"]["calibration"]["sha256"]):
            raise ValueError("Calibration split changed or overlaps the labelled test")
        cls = summarize_report(report)["classification"]
        summary["methods"][name] = {
            "bytes": size, "validation_rmse": rmse, "test_rmse": run["outputs"][0]["rmse"],
            "correct": cls["correct"][method], "top1": cls["top1"][method],
            "vs_ptq": cls["vs_baseline"] if method == "candidate" else None,
        }
    return write_json_new(folder / "comparison.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--output", required=True, type=Path)
    scale_args = parser.add_mutually_exclusive_group()
    scale_args.add_argument("--stress", action="store_true", help="Shortcut for --scale 32")
    scale_args.add_argument("--scale", type=int, choices=[2**i for i in range(8)], default=1,
                            help="Scale one hidden channel and compensate downstream (default 1)")
    parser.add_argument("--run", action="store_true", help="Run the SDK search and separate labelled test")
    parser.add_argument("--compare-sdk", action="store_true", help="Also benchmark Toolkit2 auto_hybrid defaults")
    parser.add_argument("--audit-holdout", action="store_true",
                        help="Require zero new errors against ONNX in the independent recheck")
    parser.add_argument("--strategy", choices=["sensitivity", "greedy"], default="sensitivity")
    args = parser.parse_args()
    if args.compare_sdk and not args.run:
        parser.error("--compare-sdk requires --run")
    scale = 32 if args.stress else args.scale
    folder = args.output
    folder.mkdir(parents=True)
    x, y = load_digits(return_X_y=True)
    x = x / 16
    rng = np.random.default_rng(2026)
    order = rng.permutation(len(y))
    train, cal, val, holdout, test = np.split(order, [1200, 1296, 1424, 1552])
    weights = fit(x[train], y[train], rng, scale)
    model = folder / "digits.onnx"
    onnx.save(build_model(weights), str(model))
    for name, split in (("dataset", cal), ("validation", val), ("holdout", holdout), ("test", test)):
        (folder / name).mkdir()
        labels = {}
        for i in split:
            path = f"{name}/{i:04d}.npy"
            np.save(folder / path, x[i].reshape(1, 1, 8, 8).astype(np.float32), allow_pickle=False)
            labels[path] = int(y[i])
        (folder / f"{name}.txt").write_text("\n".join(labels) + "\n", encoding="ascii", newline="\n")
        if name in ("test", "holdout"):
            file = "labels.json" if name == "test" else "holdout-labels.json"
            (folder / file).write_text(json.dumps({
                "schema_version": 1, "output": "logits", "labels": labels}, indent=2), encoding="ascii")
    dataset = folder / "dataset.txt"
    plan, _ = make_plan(model, "rk3588", [], dataset, mode="ptq")
    recipe = save_recipe(folder / "ptq.json", plan, dataset)
    print(recipe)
    if args.run:
        search = folder / "search"
        result = tune(recipe, folder / "validation.txt", search, holdout=folder / "holdout.txt",
                      holdout_labels=folder / "holdout-labels.json" if args.audit_holdout else None,
                      budget=6, max_fp16_groups=2, max_rmse=["logits=0.02"], strategy=args.strategy)
        if result["decision"]["status"] != "confirmed":
            if args.compare_sdk:
                print(compare_sdk(folder, scale, result, None))
            print("No confirmed candidate. See the study in the search directory.")
            raise SystemExit(3)
        report = assess(search / "recommended.json", folder / "test.txt", against=recipe,
                        class_labels=folder / "labels.json")
        print(write_json_new(folder / "report.json", report))
        print(json.dumps(report["classification"]["top1"], indent=2))
        if args.compare_sdk:
            print(compare_sdk(folder, scale, result, report))


if __name__ == "__main__":
    main()
