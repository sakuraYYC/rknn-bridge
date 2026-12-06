"""Exercise the image dataset CLI and the PTQ wizard with an installed target SDK."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image


def run_cli(*args, answers=None):
    environment = dict(os.environ, PYTHONIOENCODING="utf-8")
    subprocess.run([sys.executable, "-m", "rknn_bridge", *args],
                   check=True, input=answers, encoding="utf-8", env=environment)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="The 32x32 RGB model from examples/make_demo.py")
    parser.add_argument("target", choices=("rk3588", "rv1126"))
    parser.add_argument("--output", type=Path, help="Keep the compiled model at this new path")
    parser.add_argument("--branched", type=Path, help="Also compile the RK3588 two-head demo with a layer prefix")
    args = parser.parse_args()
    with TemporaryDirectory() as temp:
        base = Path(temp)
        images = base / "输入 图片"
        images.mkdir()
        rng = np.random.default_rng(42)
        for index in range(4):
            pixels = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(images / f"样本 {index}.png")
        output = args.output or base / "ptq.rknn"
        wizard = ["quantize", args.model, "--target", args.target, "--output", output]
        calibration = base / "calibration"
        if args.target == "rv1126":
            run_cli("dataset", images, "-o", calibration, "--limit", "3", "--seed", "2")
            wizard.extend(["--dataset", calibration / "dataset.txt"])
            # PTQ, signed dynamic fixed point, normal calibration.
            answers = ["1", "3", "2"]
            expected_count = 3
        else:
            # Directory picker alternative, PTQ, W8A8, normal calibration, channel granularity.
            answers = ["2", str(images), str(calibration), "1", "2", "2", "2"]
            expected_count = 4
        run_cli(*wizard, answers="\n".join(answers) + "\n")
        rows = (calibration / "dataset.txt").read_text(encoding="ascii").splitlines()
        assert len(rows) == expected_count and all((calibration / row).is_file() for row in rows)
        assert output.stat().st_size > 0
        print(f"{args.target}: wizard compiled {expected_count} samples, {output.stat().st_size} output bytes")
        if args.branched:
            mixed, holdout = base / "mixed.rknn", base / "split"
            run_cli("dataset", images, "-o", holdout, "--validation-count", "2")
            params = [args.branched, "--target", args.target, "--dataset", holdout / "dataset.txt"]
            candidate, baseline = base / "mixed.json", base / "base.json"
            run_cli("plan", *params, "--quant-mode", "hybrid", "--keep-layer", "luma/*", "--save-recipe", candidate)
            run_cli("plan", *params, "--quant-mode", "ptq", "--save-recipe", baseline)
            run_cli("replay", candidate, "-o", mixed)
            assert mixed.read_bytes()[:4] == b"RKNN"
            run_cli("evaluate", candidate, "--against", baseline, "--validation", holdout / "validation.txt",
                    "-o", base / "metrics.json")
            run_cli("check-report", base / "metrics.json", "--require-disjoint",
                    "--max-rmse-delta", "luma/result=0")
            report = json.loads((base / "metrics.json").read_text(encoding="utf-8"))
            assert report["candidate"]["samples"] == 2
            assert report["candidate"]["validation_rows_matching_calibration_content"] == 0
            assert {v["name"] for v in report["candidate_minus_baseline"]} == {"luma/result", "edges"}


if __name__ == "__main__":
    main()
