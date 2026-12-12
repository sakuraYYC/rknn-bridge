"""Compile a controlled scale sweep and audit both search policies on complete spaces."""

import argparse
from importlib.metadata import version
from pathlib import Path
import subprocess
import sys

from rknn_bridge.json_input import read_json
from rknn_bridge.lab_report import summarize_report
from rknn_bridge.recipe import write_json_new
from rknn_bridge.search import STRATEGIES
from rknn_bridge.study import decide, replay_strategy, validate_study, verify_model
from rknn_bridge.tuning import tune


SCALES = [2**i for i in range(8)]


def check_equal(left, right, message):
    if left != right:
        raise ValueError(message)


def read_study(folder):
    study = validate_study(read_json(folder / "study.json"))
    if not verify_model(study, decide(study), folder / "recommended.rknn")["passed"]:
        raise ValueError(f"Artifact failed verification in {folder}")
    return study


def comparison(folder, scale, *, verify_only):
    search = read_study(folder / "search")
    verdict = decide(search)
    check_equal(verdict["status"], "confirmed", "A comparison requires a confirmed candidate")
    check_equal(search["strategy"], "sensitivity", "Run the sensitivity search for the main study")
    summary = read_json(folder / "comparison.json")
    report = read_json(folder / "report.json")
    auto = read_json(folder / "sdk-test.json")
    check_equal((summary["scale"], summary["selected"], summary["model_sha256"]),
                (scale, verdict["recommended"], search["model_sha256"]), "Unexpected model or scale")
    check_equal(summary["test_sha256"], report["validation_tensors_sha256"], "Test split mismatch")
    check_equal(summary["test_sha256"], auto["validation_tensors_sha256"], "SDK test split mismatch")
    for method, item in (("tune", report), ("auto-hybrid", auto)):
        metrics = summarize_report(item)["classification"]
        for key in ("correct", "top1"):
            check_equal(metrics[key]["candidate"], summary["methods"][method][key], f"Wrong {method} {key}")
            check_equal(metrics[key]["baseline"], summary["methods"]["ptq"][key], "Wrong PTQ score")
        check_equal(metrics["vs_baseline"], summary["methods"][method]["vs_ptq"], "Wrong paired changes")
    # Additional exhaustive trials are for retrospective policy evaluation
    # only. They never receive the holdout set or any test examples.
    audit = folder / "space"
    if not verify_only and not audit.exists():
        tune(folder / "ptq.json", folder / "validation.txt", audit, budget=7,
             max_rmse=["logits=0.02"], max_fp16_groups=2)
    space = read_study(audit)
    for key in ("model_sha256", "limits", "groups", "target", "sdk_version"):
        check_equal(space[key], search[key], f"Audit mismatch: {key}")
    check_equal(space["splits"], {k: v for k, v in search["splits"].items() if k != "holdout"},
                "Audit used the wrong splits")
    policy = {s: replay_strategy(space, s, search["budget"] - 1) for s in STRATEGIES}
    replayed = policy["sensitivity"]
    by_id = {t["id"]: t for t in space["trials"]}
    for live, trial in zip(search["trials"], replayed["attempts"], strict=True):
        for key in ("groups", "bytes", "rmse"):
            check_equal(live[key], by_id[trial][key], f"Replay differs from actual compiler search: {key}")
    live = next(t for t in search["trials"] if t["id"] == verdict["recommended"])
    check_equal(live["groups"], by_id[replayed["selected"]]["groups"], "Replay selected a different recipe")
    sample = {"study": search, "space": space, "comparison": summary, "replay": policy,
              "classification": summarize_report(report)["classification"]}
    identity = (summary["test_sha256"], search["splits"], report["classification"]["truth"],
                report["classification"]["reference"])
    return sample, identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--output", required=True, type=Path, help="New directory for all measurements")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="Reuse completed experiments and build missing ones")
    mode.add_argument("--verify-only", action="store_true", help="Recompute the summary without invoking Docker")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=args.resume or args.verify_only)
    scales = {}
    common = None
    for scale in SCALES:
        folder = args.output / f"scale-{scale}"
        if not args.verify_only and not folder.exists():
            subprocess.run([sys.executable, str(Path(__file__).with_name("digits.py")),
                            "--run", "--compare-sdk", "--scale", str(scale), "-o", str(folder)], check=True)
        sample, identity = comparison(folder, scale, verify_only=args.verify_only)
        if common is not None:
            check_equal(common, identity, "Inputs, labels or reference predictions differ across scales")
        common = identity
        scales[str(scale)] = sample
        print(f"{scale}x", {m: v["correct"] for m, v in sample["comparison"]["methods"].items()},
              {m: v["first_feasible_at"] for m, v in sample["replay"].items()}, flush=True)
    path = args.output / "sweep.json"
    if path.exists():
        check_equal(read_json(path)["scales"], scales, "The saved summary no longer matches its runs")
        print("Verified", path)
    elif args.verify_only:
        raise FileNotFoundError(path)
    else:
        tools = {key: version(key) for key in ("scikit-learn", "numpy", "onnx")}
        print(write_json_new(path, {"schema_version": 1, "host": tools, "scales": scales}))


if __name__ == "__main__":
    main()
