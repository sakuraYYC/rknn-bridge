"""Exercise the diagnostic script without a board or vendor binaries."""

from pathlib import Path
import runpy

import numpy as np
import onnx
import onnxruntime as ort
import pytest

from rknn_bridge.board import probe
from rknn_bridge.fingerprints import file_digest
from rknn_bridge.json_input import read_json
from rknn_bridge.recipe import write_json_new

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
audit = runpy.run_path(str(EXAMPLES / "softsign_audit.py"))
demo = runpy.run_path(str(EXAMPLES / "layernorm_demo.py"))


def test_diagnostics_keep_a_separate_fresh_holdout_and_check_every_control(tmp_path):
    source = tmp_path / "source"
    demo["make_demo"](source, softsign=True)
    demo["make_demo"](tmp_path / "fresh", softsign=True, fresh_holdout=True)
    parts = {}
    for folder in (source, tmp_path / "fresh"):
        for stage in ("cal", "validation", "holdout"):
            names = (folder / (stage + ".txt")).read_text().splitlines()
            parts[folder.name, stage] = [(folder / n).read_bytes() for n in names]
    for stage in ("cal", "validation"):
        assert parts["source", stage] == parts["fresh", stage]
    assert len(set(sum(parts.values(), []))) == 16 + 8 + 8 + 32
    for method in audit["METHODS"]:
        folder = tmp_path / method
        folder.mkdir()
        model = folder / "model.onnx"
        onnx.save(audit["variant"](source / "model.onnx", method), model)
        recipe = write_json_new(folder / "ptq.json", dict(schema_version=1, model="model.onnx", target="rk3588",
                                dataset="../source/cal.txt", quant_mode="ptq"))
        plan = probe(recipe, source / "validation.txt", folder / "probe", list(range(1, 9)),
                     fallback_layout="NCHW")
        binary = folder / "bin/candidate.rknn"
        binary.parent.mkdir()
        binary.write_bytes(b"fixture")
        runtime = {"kind": "runtime", "artifact_sha256": file_digest(binary), "probe_sha256": file_digest(plan),
                   "samples": []}
        session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        for i in range(8):
            x = np.load(source / f"validation-{i}.npy", allow_pickle=False)
            y = session.run(None, {"image": x})[0].flatten()
            runtime["samples"].append({"sample": i + 1, "outputs": [{"argmax": int(y.argmax()), "values": y.tolist()}]})
        write_json_new(folder / "runtime.json", runtime)
        write_json_new(folder / "report.json", {
            "candidate": {"artifact_sha256": file_digest(binary)}, "model_sha256": file_digest(model),
            "validation_tensors_sha256": read_json(plan)["validation_tensors_sha256"],
            "drift": {"original_sha256": file_digest(source / "model.onnx"), "end_to_end": [{"rmse": 0.}],
                      "preflight": {"max_abs_error": 0.}}})
    rows, vectors = audit["compare"](tmp_path, source)
    assert len(rows) == 4 and vectors["reference"].shape == (512,)
    assert all(row["rmse"] < 1e-5 and row["negative"] == 256 for row in rows)
    (tmp_path / "abs/probe/s1-i0.bin").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="abs input/output"):
        audit["compare"](tmp_path, source)
