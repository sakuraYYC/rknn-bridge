"""Add an equalized PTQ control to an existing digits scale sweep.

Each scale must independently pass all float-output checks. Only identical
transformed bytes, calibration files, prepared tensors and labels can share
the SDK control. Source models and the original search results stay intact.
"""

import argparse
from pathlib import Path
import tempfile

import onnx

from rknn_bridge.assessment import assess
from rknn_bridge.classification import read_labels, summarize
from rknn_bridge.equalize import balance_graph, equalize, verify_outputs
from rknn_bridge.fingerprints import DatasetFingerprints, dataset_signature, file_digest
from rknn_bridge.inspect_model import inspect_model
from rknn_bridge.json_input import read_json
from rknn_bridge.lab_report import summarize_report
from rknn_bridge.plan import make_plan, read_dataset
from rknn_bridge.recipe import save_recipe, write_json_new
from rknn_bridge.runner import convert
from rknn_bridge.scale_evidence import DOCUMENT, scale_notes
from rknn_bridge.study import decide, validate_study, verify_model
from rknn_bridge.validation import prepare_validation


def require(value, label):
    if not value:
        raise ValueError(f"Cannot reuse the quantized control: {label}")


def prove_inputs(folder, source, balanced, study, expected_test, reference):
    info = inspect_model(source)
    # Repeat the CPU check on *every* split after freezing the transformation.
    # Test labels are only checked after each model's weights have been frozen.
    with tempfile.TemporaryDirectory() as scratch:
        all_rows = []
        for split, name in (("calibration", "dataset"), ("validation", "validation"),
                            ("holdout", "holdout"), ("test", "test")):
            files = read_dataset(folder / f"{name}.txt", len(info["inputs"]))
            rows = prepare_validation(info, files, scratch)
            all_rows.extend(rows)
            if split == "calibration":
                digest = dataset_signature(DatasetFingerprints().rows(files))
                require(digest == study["splits"][split]["sha256"], "calibration content")
            else:
                expected = study["splits"][split]["sha256"] if split != "test" else expected_test
                require(dataset_signature(DatasetFingerprints().rows(rows)) == expected, f"{split} inputs")
        proof = verify_outputs(onnx.load(source), onnx.load(balanced), info["inputs"], all_rows)
    name, labels = read_labels(folder / "labels.json", folder / "test.txt", info)
    require(name == "logits" and labels == reference["truth"], "source labels")
    return proof


def prepare(folder, dest, record, verify):
    study = validate_study(read_json(folder / "search" / "study.json"))
    require(study == record["study"] and decide(study)["status"] == "confirmed", "search")
    require(verify_model(study, decide(study), folder / "search" / "recommended.rknn")["passed"], "artifact")
    original = read_json(folder / "report.json")
    summary = record["comparison"]
    source = folder / "digits.onnx"
    require(summary == read_json(folder / "comparison.json"), "comparison")
    require(file_digest(source) == original["model_sha256"] == study["model_sha256"]
            == summary["model_sha256"], "model")
    require((study["target"], study["sdk_version"]) == ("rk3588", "2.5.0"), "compiler")
    require(summary["test_sha256"] == original["validation_tensors_sha256"], "test data")
    require(summarize_report(original)["classification"] == record["classification"], "test results")
    balanced = dest / "equalized.onnx"
    if not verify:
        equalize(source, folder / "validation.txt", dest)
    details = read_json(dest / "equalization.json")
    expected, updated = balance_graph(onnx.load(source))
    require(details["source_sha256"] == study["model_sha256"] and details["pairs"] == updated["pairs"]
            and details["skipped"] == updated["skipped"], "transformation report")
    require(file_digest(balanced) == details["equalized_sha256"]
            and expected.SerializeToString() == balanced.read_bytes(), "transformation bytes")
    reference = original["classification"]
    proof = prove_inputs(folder, source, balanced, study, summary["test_sha256"], reference)
    signature = (details["equalized_sha256"], proof["tensors_sha256"], study["splits"], summary["test_sha256"],
                 reference["truth"], reference["reference"])
    return signature, {"model_sha256": details["equalized_sha256"], "verification": proof,
                       "pairs": details["pairs"]}, reference


def measure(folder, output, signature, verify):
    model = output / "scale-1" / "equalized.onnx"
    dataset = folder / "dataset.txt"
    recipe = output / "equalized-ptq.json"
    artifact = output / "equalized-ptq.rknn"
    if not verify:
        plan, rows = make_plan(model, "rk3588", [], dataset, mode="ptq")
        save_recipe(recipe, plan, dataset)
        convert(plan, rows, artifact)
        write_json_new(output / "artifact.json", {"sha256": file_digest(artifact), "bytes": artifact.stat().st_size})
    require(read_json(output / "artifact.json") == {"sha256": file_digest(artifact),
                                                      "bytes": artifact.stat().st_size}, "RKNN artifact")
    reports = {}
    for split in ("validation", "holdout", "test"):
        path = output / f"{split}.json"
        if not verify:
            labels = folder / "labels.json" if split == "test" else None
            write_json_new(path, assess(recipe, folder / f"{split}.txt", class_labels=labels,
                                        original_model=folder / "digits.onnx"))
        report = read_json(path)
        current = report["candidate"]
        expected = signature[3] if split == "test" else signature[2][split]["sha256"]
        require(report["model_sha256"] == signature[0] and report["validation_tensors_sha256"] == expected,
                f"{split} model or data")
        require(current["calibration_content_sha256"] == signature[2]["calibration"]["sha256"]
                and current["validation_rows_matching_calibration_tensors"] == 0, "calibration or overlap")
        require(current["settings"] == {"target": "rk3588", "family": "toolkit2", "version": "2.5.0",
                                        "quant_mode": "ptq"}, "quantization settings")
        require([item["name"] for item in current["outputs"]] == ["logits"], "unexpected outputs")
        reports[split] = report
    classification = reports["test"]["classification"]
    require((classification["truth"], classification["reference"]) == signature[4:], "reference predictions")
    return {"bytes": artifact.stat().st_size, **{f"{k}_rmse": v["candidate"]["outputs"][0]["rmse"]
                                                 for k, v in reports.items()}}, classification


def run(source, output, verify=False):
    sweep = read_json(source / "sweep.json")
    records = sweep["scales"]
    require(set(records) == {str(2**i) for i in range(8)}, "incomplete scales")
    output.mkdir(parents=True, exist_ok=verify)
    shared, baselines = None, {}
    for key, record in records.items():
        name = f"scale-{key}"
        signature, evidence, reference = prepare(source / name, output / name, record, verify)
        require(shared is None or shared == signature, "different balanced graphs, labels or splits")
        shared = signature
        record["comparison"]["equalization"] = evidence
        baselines[key] = reference["baseline"]
        print(key + "x", "same transformed graph", signature[0][:12], evidence["verification"]["rows"], flush=True)
    metric, cls = measure(source / "scale-1", output, shared, verify)
    for key, record in records.items():
        result = summarize(dict(cls, baseline=baselines[key]), len(cls["truth"]), baseline=True)
        folder = source / f"scale-{key}"
        path = output / f"scale-{key}" / "drift.json"
        if not verify:
            ledger = (read_json(output / "validation.json") if key == "1" else
                      assess(output / "equalized-ptq.json", folder / "validation.txt",
                             original_model=folder / "digits.onnx"))
            write_json_new(path, ledger["drift"])
        drift = read_json(path)
        require(drift["original_sha256"] == record["study"]["model_sha256"]
                and drift["transformed_sha256"] == shared[0]
                and drift["tensors_sha256"] == record["study"]["splits"]["validation"]["sha256"]
                and drift["float"][0]["max_abs"] <= 1e-5
                and drift["quantization"][0]["rmse"] == metric["validation_rmse"], "drift identity")
        record["comparison"]["equalization"]["drift"] = drift
        methods = record["comparison"]["methods"]
        require(result["correct"]["baseline"] == methods["ptq"]["correct"], "PTQ score")
        paired = result["vs_baseline"]
        delta = {k: len(paired[k]) for k in ("changed", "regressed", "rescued")}
        delta["first_regressions"] = paired["regressed"][:5]
        methods["cle-ptq"] = {**metric, "correct": result["correct"]["candidate"],
                              "top1": result["top1"]["candidate"], "vs_ptq": delta}
        print(key + "x", methods["cle-ptq"], flush=True)
    summary = output / "sweep.json"
    if verify:
        require(read_json(summary) == sweep, "saved summary")
        require((output / DOCUMENT).read_text(encoding="utf-8") == scale_notes(records), "local knowledge table")
        print("Verified", summary)
    else:
        print(write_json_new(summary, sweep))
        (output / DOCUMENT).write_text(scale_notes(records), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Completed directory from examples/scale_sweep.py")
    parser.add_argument("-o", "--output", type=Path, required=True, help="New directory for the balanced PTQ control")
    parser.add_argument("--verify-only", action="store_true", help="Repeat CPU checks and audit results without Docker")
    args = parser.parse_args()
    run(args.source, args.output, args.verify_only)
