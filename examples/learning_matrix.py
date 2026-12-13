"""Reduce equal-budget public experiments to an offline evidence file. No paths or weights."""

import argparse
import json
from pathlib import Path

from rknn_bridge.json_input import canonical_digest, read_json
from rknn_bridge.learning import challenge, models
from rknn_bridge.learning.registry import Registry
from rknn_bridge.recipe import write_text_new
from rknn_bridge.study import validate_study


def collect(experiments):
    prefix = {}
    versions = []
    for name, bank, folder in experiments:
        folder = Path(folder)
        result = read_json(folder / "result.json")
        plan = read_json(folder / "plan.json")
        if plan != result["plan"] or not plan["reuse"]:
            raise ValueError("Expected a frozen, reusable inference plan.")
        spec = models.Model.parse(plan["model"])
        report = Registry(bank).store(spec.key).checked(plan["version"])
        if report["adapter_sha256"] != plan["adapter_sha256"] or models.from_report(report) != spec:
            raise ValueError("The study used another model or another adapter.")
        graphs, rows = challenge.collect_run(folder, report)
        for shared in graphs:
            if prefix.setdefault(shared["seed"], shared) != shared:
                raise ValueError("The control run or prefix changed across engines.")
        versions.append({"name": name, "report": report, "rows": rows})
    return {
        "schema_version": 1,
        "kind": "rknn-bridge.paired-search",
        "shared": list(prefix.values()),
        "versions": versions,
    }


def board_example(folder, model):
    """Save only precomputed values for the bundled public synthetic model."""
    import numpy as np
    import onnxruntime as ort

    from rknn_bridge import board, profiling
    from rknn_bridge.fingerprints import file_digest
    from rknn_bridge.sdk_evaluate import reference_input

    folder = Path(folder)
    package = folder / "package"
    proof = board.verify_replay(package, folder / "board.json", model)
    if proof != read_json(package / "board-check.json"):
        raise ValueError("The recorded board result could not be reproduced.")
    contract = read_json(package / "contract.json")
    session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    values = []
    replay = read_json(folder / "board.json")
    (port,) = contract["inputs"]
    for sample, observed in zip(contract["samples"], replay["samples"], strict=True):
        raw = (
            np.fromfile(package / sample["inputs"][0]["file"], dtype="<f4")
            .reshape(port["shape"])
            .astype(port["dtype"])
        )
        x = reference_input(
            raw, port, dict(port, layout_ori=port["layout"].lower()), port["mean"], port["std"]
        )
        (reference,) = session.run(None, {port["name"]: x})
        values.append([sample["sample"], reference.flatten().tolist(), observed["outputs"][0]["values"]])
    times = [folder / f"measured-{i}.json" for i in range(3)]
    profile = profiling.board_profile(package, times)
    return {
        "study": validate_study(read_json(package / "study.json")),
        "ports": read_json(folder / "actual-ports.json"),
        "sha256": file_digest(package / "board-check.json"),
        "check": proof,
        "values": values,
        "profile": profile,
        "logs": [read_json(p) for p in times],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--entry", action="append", nargs=3, metavar=("LABEL", "BANK", "RUN"), required=True
    )
    parser.add_argument("--board", nargs=2, metavar=("EVIDENCE", "ONNX"))
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    result = collect(args.entry)
    if args.board:
        result["board"] = board_example(*args.board)
    from rknn_bridge.learning.matrix import verify

    verify(result)
    write_text_new(
        args.output, json.dumps(result, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n"
    )
    print(canonical_digest(result))


if __name__ == "__main__":
    main()
