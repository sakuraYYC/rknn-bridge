"""Acceptance receipts, independent runtime reconciliation and portable bundles."""

from contextlib import contextmanager
import math
import os
from pathlib import Path
import shutil
import tempfile

from .board import board_blocked, input_contract, probe
from .dataset import _publish
from .fingerprints import file_digest
from .json_input import read_json
from .recipe import write_json_new
from .study import decide, validate_study, verify_model

NATIVE = Path(__file__).with_name("native_runner")
SEALED_FILES = ("study.json", "validation.json", "holdout.json", "recommended.rknn",
                "recommended.json", "compiler.json")
SOURCES = ("CMakeLists.txt", "common.hpp", "npu.hpp", "run.cpp", "tail.hpp")


@contextmanager
def directory(destination):
    """Only expose a complete tree. No overwrites, including an empty destination."""
    destination = Path(destination).absolute()
    if os.path.lexists(destination):
        raise FileExistsError(f"输出目录已存在：{destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".rknn-stage-", dir=destination.parent) as tmp:
        path = Path(tmp)
        yield path
        _publish(path, destination)


def _hashes(root, names):
    hashes = {}
    for name in names:
        if (not isinstance(name, str) or not name or name in (".", "..")
                or any(c in name for c in "/\\:\x00")):
            raise ValueError("清单只允许当前目录下的文件名。")
        path = root / name
        if path.is_symlink() or not path.is_file() or not path.stat().st_size:
            raise ValueError(f"文件缺失或无效：{name}")
        hashes[name] = file_digest(path)
    return hashes


def _sealed_files(study):
    return (*SEALED_FILES, "patch.json") if "patch_sha256" in study else SEALED_FILES


def freeze(root, plan, study, ports):
    """Called only on the recompiled, independently confirmed winner."""
    if decide(validate_study(study))["status"] != "confirmed":
        raise ValueError("只有通过独立留出复核的方案可以生成验收戳。")
    if plan.get("patch_sha256") != study.get("patch_sha256"):
        raise ValueError("补丁指纹与验收实验不匹配。")
    if "patch_sha256" in study:
        from .graph_patch import study_patch
        study_patch(root, study)
    layouts = dict(plan.get("source_layouts", {}))
    if "layout" in plan.get("media", {}):
        layouts[plan["inputs"][0]["name"]] = plan["media"]["layout"]
    inputs = input_contract(plan, fallback_layout=layouts)
    info = {"schema_version": 1, "target": plan["target"], "sdk_version": plan["version"],
            "inputs": inputs, "resize": "bilinear" if study["resize"] else "exact",
            "normalization": "compiled", "ports": ports}
    if "media" in plan:
        info["media"] = plan["media"]
    if "partition" in plan:
        info["partition"] = plan["partition"]
    write_json_new(root / "compiler.json", info)
    receipt = {"schema_version": 1, "kind": "acceptance", "status": "confirmed",
               "selected": study["decision"]["recommended"], "files": _hashes(root, _sealed_files(study))}
    write_json_new(root / "acceptance.json", receipt)


def accepted(root):
    root = Path(root)
    stamp = read_json(root / "acceptance.json")
    files = stamp.get("files", {})
    names = (*SEALED_FILES, "patch.json") if "patch.json" in files else SEALED_FILES
    if ((root / "acceptance.json").is_symlink() or stamp.get("schema_version") != 1
            or stamp.get("kind") != "acceptance" or stamp.get("status") != "confirmed"
            or files != _hashes(root, names)):
        raise ValueError("验收戳无效或报告、配方、模型的 SHA-256 不匹配。")
    study = validate_study(read_json(root / "study.json"))
    if files.get("patch.json") != study.get("patch_sha256"):
        raise ValueError("验收戳与补丁指纹不一致。")
    if "patch_sha256" in study:
        from .graph_patch import study_patch
        study_patch(root, study)
    decision = decide(study)
    if (decision["status"] != "confirmed" or decision["recommended"] != stamp.get("selected")
            or not verify_model(study, decision, root / "recommended.rknn")["passed"]):
        raise ValueError("验收戳与本次选优或模型不匹配。")
    for name in ("validation", "holdout"):
        report = read_json(root / (name + ".json"))
        run = report["candidate"]
        if (report["model_sha256"] != study["model_sha256"]
                or report["validation_tensors_sha256"] != study["splits"][name]["sha256"]
                or run["samples"] != study["splits"][name]["rows"]
                or run["calibration_content_sha256"] != study["splits"]["calibration"]["sha256"]
                or {m["name"]: m["rmse"] for m in run["outputs"]} != study["confirmation"][name]):
            raise ValueError("报告与复核所用的张量、模型或误差不一致。")
    if "classification" in study["confirmation"]:
        if any(report.get("classification", {}).get(k) != v
               for k, v in study["confirmation"]["classification"].items()):
            raise ValueError("留出分类预测记录不一致。")
    compiler = read_json(root / "compiler.json")
    if "partition" in compiler:
        from .partition import verify_split
        part = verify_split(root, study)
        if any(part[k] != compiler["partition"][k] for k in ("cut", "tail_sha256", "original_sha256")):
            raise ValueError("切图记录与冻结合同不一致。")
    return study, compiler


def reconcile(compiler, runtime, expected_hash):
    if (not isinstance(runtime, dict) or runtime.get("kind") != "runtime" or not runtime.get("api")
            or not runtime.get("driver") or not runtime.get("artifact_sha256")):
        raise ValueError("需要 bridge-audit 的真实运行时记录。")
    diffs = []

    def compare(key, expected, actual):
        if key.endswith(".scale"):
            ok = (type(actual) in (float, int) and math.isfinite(actual) and actual > 0
                  and math.isclose(expected, actual, rel_tol=1e-6, abs_tol=0))
        else:
            ok = type(actual) is type(expected) and actual == expected
        if not ok:
            diffs.append({"field": key, "expected": expected, "actual": actual})

    compare("artifact_sha256", expected_hash, runtime.get("artifact_sha256"))
    for kind in ("inputs", "outputs"):
        ports = runtime.get(kind)
        if not isinstance(ports, list) or not all(isinstance(v, dict) for v in ports):
            raise ValueError("回读端口格式无效。")
        expected = compiler["ports"][kind]
        compare(f"{kind}.count", len(expected), len(ports))
        for i, (a, b) in enumerate(zip(expected, ports)):
            for key in sorted(set(a) | set(b)):
                compare(f"{kind}[{i}].{key}", a.get(key), b.get(key))
    return {"kind": "readback", "schema_version": 1, "target": compiler["target"],
            "artifact_sha256": expected_hash, "runtime": {k: runtime[k] for k in
            ("kind", "api", "driver", "artifact_sha256", "inputs", "outputs")},
            "passed": not diffs, "differences": diffs}


def readback(root, runtime):
    root = Path(root)
    study, compiler = accepted(root)
    record = reconcile(compiler, read_json(runtime), study["artifact_sha256"])
    # The latest verified device observation is authoritative. Preserve earlier mismatches.
    history = root / "readbacks"
    history.mkdir(exist_ok=True)
    path = history / (file_digest(runtime) + ".json")
    if not path.exists():
        write_json_new(path, record)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        fresh = write_json_new(Path(tmp) / "readback.json", record)
        os.replace(fresh, root / "readback.json")
    return record


def verified_readback(root, study, compiler):
    observed = read_json(root / "readback.json")
    record = reconcile(compiler, observed["runtime"], study["artifact_sha256"])
    if not record["passed"] or observed != record:
        raise ValueError("板端回读与编译合同不符，拒绝装配。")
    return record


def verify_package(root, *, diagnostic=False):
    root = Path(root)
    manifest = read_json(root / "stamp.json")
    files = manifest.get("files", {})
    required = {*SEALED_FILES, "contract.json", "labels.json", "acceptance.json", "readback.json", *SOURCES}
    if (root.is_symlink() or (root / "stamp.json").is_symlink() or (root / "field-block.json").exists()
            or manifest.get("kind") != "ship" or manifest.get("status") != "confirmed"
            or manifest.get("schema_version") != 1 or not isinstance(files, dict)
            or not required.issubset(files) or _hashes(root, files) != files):
        raise ValueError("部署目录缺少验收戳或文件哈希不匹配。")
    study, compiler = accepted(root)
    verified_readback(root, study, compiler)
    contract = read_json(root / "contract.json")
    if (manifest.get("selected") != decide(study)["recommended"] or manifest.get("target") != study["target"]
            or ("patch_sha256" in study and files.get("patch.json") != study["patch_sha256"])
            or contract.get("model") != "recommended.rknn" or not contract.get("samples")
            or ("tail" in contract) != ("partition" in compiler)
            or any(contract.get(k) != v for k, v in compiler.items())
            or manifest.get("report_sha256") != files["holdout.json"]):
        raise ValueError("冻结的前处理合同或验收报告不一致。")
    if contract.get("tail"):
        if not {"tail.onnx", "split.json"}.issubset(files):
            raise ValueError("缺少切图后半段或端到端复核。")
        from .partition import verify_split
        if verify_split(root, study)["cut"] != contract["tail"]:
            raise ValueError("前处理合同的切点与验收不符。")
    seen = set()
    for row in contract["samples"]:
        index = row["sample"]
        if (type(index) is not int or index in seen or not 1 <= index <= study["splits"]["holdout"]["rows"]
                or len(row["inputs"]) != len(compiler["inputs"])):
            raise ValueError("部署合同的样本编号或输入数量无效。")
        seen.add(index)
        for j, p in enumerate(row["inputs"]):
            if (p["file"] != f"s{index}-i{j}.bin" or not files.get(p["file"])
                    or files[p["file"]] != p["sha256"]
                    or (root / p["file"]).stat().st_size != math.prod(compiler["inputs"][j]["shape"]) * 4):
                raise ValueError("样本与合同指纹不一致。")
    if not diagnostic:
        from .board import local_check
        report = local_check(root, study)
        if report and not report["passed"]:
            raise ValueError("板端复核未通过，禁止交付或调度。")
    return manifest


def ship(root, output, *, holdout, labels=None, samples=(1,), include_simulator=False):
    root = Path(root)
    study, compiler = accepted(root)
    verified_readback(root, study, compiler)
    if board_blocked(root):
        raise ValueError("板端复核未通过，请重新实验并独立验收后再装配。")
    if (root / "field-block.json").exists():
        raise ValueError("现场批次未通过复核，须用独立数据重新验收。")
    from .field import past_batches
    for _, data in past_batches(root, study):
        if not data["passed"]:
            raise ValueError("回灌记录未通过，拒绝装配。")
    classes = study["confirmation"].get("classification", {}).get("classes")
    names = read_json(labels) if labels else [str(i) for i in range(classes or 0)]
    if (not isinstance(names, list) or (classes and len(names) != classes)
            or any(not isinstance(s, str) or not s.strip() for s in names)):
        raise ValueError("标签文件须为与分类类别数一致的非空名称数组。")
    with directory(output) as stage:
        for name in (*_sealed_files(study), "acceptance.json", "readback.json"):
            shutil.copyfile(root / name, stage / name)
        for name in SOURCES:
            shutil.copyfile(NATIVE / name, stage / name)
        with tempfile.TemporaryDirectory() as tmp:
            layouts = {i["name"]: i["layout"] for i in compiler["inputs"]}
            path = probe(root / "recommended.json", holdout, Path(tmp) / "probe", samples,
                         report=root / "holdout.json", resize=study["resize"], fallback_layout=layouts)
            doc = read_json(path)
            if doc["inputs"] != compiler["inputs"]:
                raise ValueError("验收时输入与装配时的布局、类型或归一化参数发生变化。")
            for file in path.parent.glob("*.bin"):
                shutil.copyfile(file, stage / file.name)
        contract = dict(compiler, samples=doc["samples"], model="recommended.rknn")
        if (root / "split.json").exists() or (root / "tail.onnx").exists():
            from .partition import verify_split
            split = verify_split(root, study)
            for name in ("tail.onnx", "split.json"):
                shutil.copyfile(root / name, stage / name)
            contract.update(tail=split["cut"])
        write_json_new(stage / "contract.json", contract)
        write_json_new(stage / "labels.json", names)
        if include_simulator:
            from .replay import include_simulator as copy_sources
            copy_sources(root, stage, study)
        manifest = {"kind": "ship", "schema_version": 1, "status": "confirmed",
                    "target": study["target"], "selected": decide(study)["recommended"],
                    "report_sha256": file_digest(stage / "holdout.json"),
                    "files": _hashes(stage, sorted(p.name for p in stage.iterdir()))}
        write_json_new(stage / "stamp.json", manifest)
        verify_package(stage)
    return Path(output) / "stamp.json"
