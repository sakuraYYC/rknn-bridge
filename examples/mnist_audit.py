"""Reproduce the unmodified Model Zoo MNIST-12 audit with local files only.

See docs/mnist-audit.md for the two input sources. The test set is never used
to search, adjust limits or choose a different recipe after a failed retest.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import onnxruntime as ort

from rknn_bridge.assessment import assess
from rknn_bridge.case_note import case_note
from rknn_bridge.fingerprints import file_digest
from rknn_bridge.json_input import read_json
from rknn_bridge.lab_report import summarize_report
from rknn_bridge.plan import make_plan
from rknn_bridge.recipe import save_recipe, write_json_new
from rknn_bridge.study import decide, validate_study
from rknn_bridge.tuning import tune

MODEL = "5c688690f8bacf667d4c2074af5ad0646ca328d7ab03eccf944a65b320171bdd"
DATASET = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"
OUTPUT = "Plus214_Output_0"
LIMIT = 0.0880634192  # Frozen at 1% of the calibration logits RMS before search.


def prepare(model, dataset, folder):
    if file_digest(model) != MODEL or file_digest(dataset) != DATASET:
        raise ValueError("Input hashes differ from the audited MNIST-12 ONNX or Keras MNIST archive")
    session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    folder.mkdir(parents=True)
    with np.load(dataset, allow_pickle=False) as data:
        train, test, truth = data["x_train"], data["x_test"], data["y_test"]
    cal, val, hold = np.split(np.random.default_rng(2026).permutation(len(train))[:640], [128, 384])
    seen, calibration, labels = set(), [], {}
    for name, indices in (("cal", cal), ("val", val), ("hold", hold), ("test", range(len(test)))):
        (folder / name).mkdir()
        paths = []
        for i in indices:
            image = test[i] if name == "test" else train[i]
            key = hashlib.sha256(image).digest()
            if key in seen:
                raise ValueError(f"Repeated image in {name} at index {i}")
            seen.add(key)
            path = f"{name}/{i:05d}.npy"
            tensor = image.astype(np.float32)[None, None, :, :] / 255
            np.save(folder / path, tensor, allow_pickle=False)
            paths.append(path)
            if name == "cal":
                calibration.append(session.run([OUTPUT], {"Input3": tensor})[0])
            if name == "test":
                labels[path] = int(truth[i])
        (folder / f"{name}.txt").write_text("\n".join(paths) + "\n", encoding="ascii", newline="\n")
    rms = float(np.sqrt(np.mean(np.square(np.asarray(calibration, dtype=np.float64)))))
    if abs(rms * 0.01 - LIMIT) > 1e-6:
        raise ValueError("The calibration RMS differs from the reference run")
    write_json_new(folder / "labels.json", {"schema_version": 1, "output": OUTPUT, "labels": labels})
    for mode in ("ptq", "auto-hybrid"):
        plan, _ = make_plan(model, "rk3588", [], folder / "cal.txt", mode=mode)
        save_recipe(folder / f"{mode}.json", plan, folder / "cal.txt")
    return rms


def snapshot(folder, rms):
    study = validate_study(read_json(folder / "search/study.json"))
    report = read_json(folder / "test.json")
    for key, mode in (("candidate", "auto-hybrid"), ("baseline", "ptq")):
        run = report[key]
        if (run["calibration_content_sha256"] != study["splits"]["calibration"]["sha256"]
                or run["validation_rows_matching_calibration_tensors"] != 0
                or run["settings"]["quant_mode"] != mode or run["samples"] != 10000):
            raise ValueError("Test inputs, calibration or recipe mismatch")
    if study["model_sha256"] != MODEL or report["model_sha256"] != MODEL:
        raise ValueError("The model changed")
    summary = {"schema_version": 1, "dataset_sha256": DATASET, "calibration_logit_rms": rms,
               "test_sha256": report["validation_tensors_sha256"], "study": study,
               "report": summarize_report(report)}
    if study["confirmation"]:
        holdout = read_json(folder / "search/holdout.json")
        result = summarize_report(holdout)
        if (holdout["validation_tensors_sha256"] != study["splits"]["holdout"]["sha256"]
                or result["outputs"][0]["rmse"] != study["confirmation"]["holdout"][OUTPUT]):
            raise ValueError("Holdout report differs from the retest")
        summary["holdout"] = result
    return summary


def run(folder, rms):
    search = folder / "search"
    tune(folder / "ptq.json", folder / "val.txt", search, holdout=folder / "hold.txt",
         budget=14, max_fp16_groups=2, max_rmse=[f"{OUTPUT}={LIMIT}"])
    # Always compare the same two controls. Do not reselect on test accuracy.
    test = assess(folder / "auto-hybrid.json", folder / "test.txt", against=folder / "ptq.json",
                  class_labels=folder / "labels.json")
    write_json_new(folder / "test.json", test)
    record = snapshot(folder, rms)
    write_json_new(folder / "audit.json", record)
    note = case_note(record["study"], "MNIST12")
    (folder / "MNIST12.case.md").write_text(note["markdown"], encoding="utf-8", newline="\n")
    print("Search verdict:", decide(record["study"])["status"])
    print("Test Top-1:", record["report"]["classification"]["top1"])
    print("Audit completed. See", folder / "audit.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--run", action="store_true", help="Run Toolkit2 search and test both fixed controls")
    parser.add_argument("--attribute", action="store_true", help="After --run, replay the largest holdout error")
    args = parser.parse_args()
    if args.attribute and not args.run:
        parser.error("--attribute requires --run")
    rms = prepare(args.model, args.dataset, args.output)
    print("Calibration logits RMS:", rms, flush=True)
    if args.run:
        run(args.output, rms)
        if args.attribute:
            from rknn_bridge.attribution import attribute
            search = args.output / "search"
            attribute(search / "study.json", args.output / "hold.txt", search / "attribution.json")


if __name__ == "__main__":
    main()
