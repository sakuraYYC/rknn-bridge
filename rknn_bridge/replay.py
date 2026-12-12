"""PC replay of sealed tensors. Toolkit2 cannot execute a loaded RKNN binary on its simulator."""

from pathlib import Path
import shutil
import tempfile

import numpy as np

from .assessment import write_manifest
from .deployment import accepted, reconcile, verify_package
from .fingerprints import DatasetFingerprints, dataset_signature, file_digest
from .json_input import read_json
from .plan import read_dataset
from .recipe import read_recipe, write_json_new
from .runner import worker_result
from .validation import prepare_validation


def _settings(recipe):
    return {k: v for k, v in read_json(recipe).items() if k not in ("dataset", "model")}


def _inputs(recipe, root, study):
    if _settings(recipe) != _settings(root / "recommended.json"):
        raise ValueError("模拟器配方与验收时冻结的设置不同。")
    plan, calibration = read_recipe(recipe)
    if (plan["target"] != study["target"] or plan["version"] != study["sdk_version"]
            or ("patch_sha256" in study and plan.get("patch_sha256") != study["patch_sha256"])
            or file_digest(plan["model"]) != study["model_sha256"]
            or dataset_signature(DatasetFingerprints().rows(calibration)) != study["splits"]["calibration"]["sha256"]):
        raise ValueError("模拟器模型、版本或校准数据与验收记录不符。")
    return plan, calibration


def include_simulator(root, stage, study):
    """Explicit opt-in only. Never silently put source models or calibration sets on a device."""
    recipe = root / "recommended.json"
    plan, calibration = _inputs(recipe, root, study)
    model = Path(plan["model"])
    shutil.copyfile(model, stage / "source.onnx")
    siblings = []
    if "partition" in plan:
        siblings.extend(["partition.json", "full.onnx"])
    if "patch_sha256" in plan:
        siblings.extend(["patch.json", "original.onnx"])
    for name in siblings:
        shutil.copyfile(model.with_name(name), stage / name)
    lines = []
    for i, row in enumerate(calibration, 1):
        names = []
        for j, src in enumerate(row):
            if src.suffix.lower() not in (".npy", ".jpeg", ".jpg", ".png", ".bmp"):
                raise ValueError("模拟器附件仅支持 NPY 和常见校准图片格式。")
            filename = f"cal-{i}-i{j}{src.suffix.lower()}"
            shutil.copyfile(src, stage / filename)
            names.append(filename)
        lines.append(" ".join(names) + "\n")
    (stage / "calibration.txt").write_text("".join(lines), encoding="ascii")
    path = write_json_new(stage / "simulator.json", dict(_settings(recipe), model="source.onnx",
                                                          dataset="calibration.txt"))
    _inputs(path, stage, study)


def _bundled_recipe(root, files):
    required = {"simulator.json", "source.onnx", "calibration.txt"}
    if not required.issubset(files):
        raise ValueError("请提供实验原配方 --recipe，或使用 ship --include-simulator 的部署包。")
    recipe = root / "simulator.json"
    raw = read_json(recipe)
    if raw.get("model") != "source.onnx" or raw.get("dataset") != "calibration.txt":
        raise ValueError("模拟器附件仅允许载入已封存的本地模型和清单。")
    for name in (root / "calibration.txt").read_text(encoding="ascii").split():
        if name not in files or not name.startswith("cal-"):
            raise ValueError("校准张量不在封存清单内。")
    return recipe


def replay_package(package, *, recipe=None):
    """A repeatable recipe check. Makes no claim about running the exported bytes."""
    root = Path(package)
    stamp = verify_package(root)
    study, compiler = accepted(root)
    if recipe is None:
        recipe = _bundled_recipe(root, stamp["files"])
    plan, calibration = _inputs(recipe, root, study)
    contract = read_json(root / "contract.json")
    cls = study["confirmation"].get("classification")
    if cls:
        plan["class_output"] = cls["output"]
    ids, tensors = [], []
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for i, sample in enumerate(contract["samples"]):
            ids.append(sample["sample"])
            row = []
            for j, (p, port) in enumerate(zip(sample["inputs"], contract["inputs"], strict=True)):
                raw = np.fromfile(root / p["file"], dtype="<f4").reshape(port["shape"])
                arr = raw.astype(port["dtype"])
                if not np.isfinite(raw).all() or not np.array_equal(raw, arr):
                    raise ValueError("部署样本不能无损还原为 ONNX 输入。")
                path = folder / f"s{i}-{j}.npy"
                np.save(path, arr, allow_pickle=False)
                row.append(path)
            tensors.append(row)
        write_manifest(folder, tensors)
        with worker_result(dict(plan, operation="trial", compiler_ports=True), calibration, None, "run.json",
                           validation_dir=folder) as path:
            result = read_json(path)
            rebuilt = file_digest(path.with_suffix(".rknn"))
    if result["samples"] != len(ids):
        raise ValueError("模拟器样本数与部署目录不一致。")
    outputs = {v["name"]: v for v in result["outputs"]}
    new, differences = [], []
    if cls:
        predictions = result["predictions"]
        for i, fp, pc in zip(ids, predictions["reference"], predictions["observed"], strict=True):
            if fp != cls["reference"][i - 1]:
                raise ValueError("回放浮点类别与原始留出记录不一致。")
            if cls["truth"][i - 1] == fp != pc:
                new.append(i)
            if cls["candidate"][i - 1] != pc:
                differences.append(i)
    matched = result["compiler_ports"] == compiler["ports"]
    passed = (matched and not differences and len(new) <= study.get("max_new_errors", 0)
              and all(outputs[k]["rmse"] <= v for k, v in study["limits"]["rmse"].items()))
    return {"kind": "simulator_replay", "schema_version": 1, "backend": "Toolkit2 recipe rebuild",
            "ran_packaged_binary": False, "stamp_sha256": file_digest(root / "stamp.json"),
            "artifact_sha256": study["artifact_sha256"], "rebuilt_sha256": rebuilt, "ports_match": matched,
            "outputs": outputs, "samples": ids, "full_holdout": len(ids) == study["splits"]["holdout"]["rows"],
            "new_errors": new, "class_disagreements": differences, "passed": passed}


def audit_rknn(artifact, recipe, validation, runtime, *, resize=False):
    """Reconstruct the intended ports from a recipe, independently read the provided artifact."""
    plan, calibration = read_recipe(recipe)
    if plan["family"] != "toolkit2" or not Path(artifact).is_file() or not Path(artifact).stat().st_size:
        raise ValueError("需要有效的 Toolkit2 产物和原始配方。")
    rows = read_dataset(Path(validation).resolve(), len(plan["inputs"]))
    raw = read_json(runtime)
    digest = file_digest(artifact)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        tensors = prepare_validation(plan, rows, root, resize)
        write_manifest(root, tensors)
        job = dict(plan, operation="evaluate", compiler_ports=True)
        with worker_result(job, calibration, None, "ports.json", validation_dir=root) as path:
            ports = read_json(path)["compiler_ports"]
    result = reconcile({"target": plan["target"], "ports": ports}, raw, digest)
    result.update(expected_ports=ports, recipe_sha256=file_digest(recipe), model_sha256=file_digest(plan["model"]),
                  sdk_version=plan["version"], diagnostic_only=True)
    return result
