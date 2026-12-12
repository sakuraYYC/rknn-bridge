"""Bind a diagnostic board replay to exact one-based rows of a PC evaluation."""

from pathlib import Path
import tempfile

import numpy as np

from .fingerprints import DatasetFingerprints, dataset_signature, file_digest
from .json_input import read_json
from .plan import read_dataset
from .recipe import read_recipe, write_json_new
from .validation import prepare_validation


def input_contract(plan, *, fallback_layout=None):
    inputs = []
    for i, p in enumerate(plan["inputs"]):
        layout = p.get("layout", "").upper() if len(p["shape"]) == 4 else "UNDEFINED"
        if layout == "UNKNOWN":
            layout = fallback_layout.get(p["name"]) if isinstance(fallback_layout, dict) else fallback_layout
        if layout not in ("NCHW", "NHWC", "UNDEFINED"):
            raise ValueError("板端需要可确定的输入布局。")
        inputs.append({"name": p["name"], "shape": p["shape"], "layout": layout, "dtype": p["dtype"],
                       "transport": "float32", "mean": (plan.get("mean_values") or [[0]] * len(plan["inputs"]))[i],
                       "std": (plan.get("std_values") or [[1]] * len(plan["inputs"]))[i]})
    return inputs


def store_sample(output, index, row):
    values = []
    for j, file in enumerate(row):
        src = np.load(file, allow_pickle=False)
        buf = src.astype("<f4")
        if not np.isfinite(buf).all() or not np.array_equal(src, buf):
            raise ValueError("板端传输到 float32 会损失精度。")
        path = output / f"s{index}-i{j}.bin"
        with path.open("xb") as stream:
            stream.write(buf.tobytes(order="C"))
        values.append({"file": path.name, "sha256": file_digest(path)})
    return {"sample": index, "inputs": values}


def probe(recipe, manifest, output, samples, *, report=None, resize=False, fallback_layout=None):
    plan, _ = read_recipe(recipe)
    rows = read_dataset(Path(manifest).resolve(), len(plan["inputs"]))
    if (not samples or len(samples) != len(set(samples))
            or any(type(i) is not int or not 1 <= i <= len(rows) for i in samples)):
        raise ValueError("探针需要没有重复、从 1 开始的有效样本编号。")
    model_hash = file_digest(plan["model"])
    output = Path(output)
    with tempfile.TemporaryDirectory() as tmp:
        tensors = prepare_validation(plan, rows, tmp, resize)
        signature = dataset_signature(DatasetFingerprints().rows(tensors))
        if report:
            data = read_json(report)
            if (data["validation_tensors_sha256"] != signature or data["model_sha256"] != model_hash
                    or data["candidate"]["samples"] != len(rows)):
                raise ValueError("探针模型或输入指纹与评估报告不一致。")
        inputs = input_contract(plan, fallback_layout=fallback_layout)
        output.mkdir(parents=True, exist_ok=False)
        doc = {"schema_version": 1, "model_sha256": model_hash, "validation_tensors_sha256": signature,
               "inputs": inputs, "outputs": [o["name"] for o in plan["outputs"]],
               "samples": [store_sample(output, i, tensors[i - 1]) for i in samples]}
        return write_json_new(output / "probe.json", doc)


def compare_board(report, plan, candidate, baseline=None):
    from .classification import summarize
    from .deployment import reconcile

    src, probe_doc = read_json(report), read_json(plan)
    inferred = {"candidate": read_json(candidate)}
    if baseline:
        inferred["baseline"] = read_json(baseline)
    if (src["model_sha256"] != probe_doc["model_sha256"]
            or src["validation_tensors_sha256"] != probe_doc["validation_tensors_sha256"]):
        raise ValueError("探针数据不对应这份模拟器报告。")
    cls = src.get("classification")
    if not cls:
        raise ValueError("缺少单标签分类记录。")
    checked = summarize(cls, src["candidate"]["samples"], "baseline" in src)
    ids = [row["sample"] for row in probe_doc["samples"]]
    if not ids or len(set(ids)) != len(ids) or any(type(i) is not int or not 1 <= i <= len(cls["truth"]) for i in ids):
        raise ValueError("探针样本编号非法。")
    table = [{"sample": i, "truth": cls["truth"][i - 1], "float": cls["reference"][i - 1]} for i in ids]
    bound = {}
    for name, result in inferred.items():
        if result.get("kind") != "runtime" or not result.get("driver"):
            raise ValueError("需要板端运行时实测记录。")
        if (not cls.get(name) or result.get("probe_sha256") != file_digest(plan)
                or [r["sample"] for r in result["samples"]] != ids):
            raise ValueError("板端回传缺样本或探针指纹不一致。")
        run = src[name]
        bound[name] = False
        if "artifact_sha256" in run or "compiler_ports" in run:
            view = {"target": run["settings"]["target"], "ports": run["compiler_ports"]}
            checked_ports = reconcile(view, result, run["artifact_sha256"])
            if not checked_ports["passed"]:
                raise ValueError(f"{name} 的板端产物或端口与模拟器评估编译不一致。")
            bound[name] = True
        for source, runtime in zip(probe_doc["inputs"], result["inputs"], strict=True):
            shape = source["shape"]
            if source["layout"] == "NCHW" and runtime["layout"] == "NHWC":
                shape = [shape[0], shape[2], shape[3], shape[1]]
            elif source["layout"] != runtime["layout"]:
                raise ValueError("不支持的输入布局转换。")
            if runtime["name"] != source["name"] or runtime["shape"] != shape:
                raise ValueError("输入端口与探针不一致。")
        output = [port["name"] for port in result["outputs"]].index(cls["output"])
        for item, row in zip(table, result["samples"], strict=True):
            actual = row["outputs"][output]
            board = actual["argmax"]
            if (actual["elements"] != cls["classes"] or type(board) is not int or not 0 <= board < cls["classes"]
                    or ("values" in actual and (len(actual["values"]) != cls["classes"]
                        or not np.isfinite(actual["values"]).all() or int(np.argmax(actual["values"])) != board))):
                raise ValueError("板端分类输出与类别合同不一致。")
            simulated = cls[name][item["sample"] - 1]
            item[name] = {"simulator": simulated, "board": board, "same": board == simulated}
    return {"kind": "board", "schema_version": 1, "model_sha256": src["model_sha256"],
            "report_sha256": file_digest(report), "probe_sha256": file_digest(plan), "artifact_verified": bound,
            "ports": {k: {key: r[key] for key in ("api", "driver", "artifact_sha256", "inputs", "outputs")}
                      for k, r in inferred.items()},
            "simulator_new_errors": checked["new_errors"]["samples"], "source_inputs": probe_doc["inputs"],
            "rows": table, "all_match": all(item[k]["same"] for item in table for k in inferred)}


def verify_replay(package, result, reference):
    """Compare a native replay with CPU execution on exactly the packaged tensors."""
    import onnxruntime as ort
    from .deployment import accepted, verify_package
    from .sdk_evaluate import OutputErrors, reference_input

    root = Path(package)
    verify_package(root, diagnostic=True)
    study, compiler = accepted(root)
    record = read_json(result)
    contract = read_json(root / "contract.json")
    original = compiler.get("partition", {}).get("original_sha256", study["model_sha256"])
    if "patch_sha256" in study:
        from .graph_patch import study_patch
        before = study_patch(root, study)["original_sha256"]
        if file_digest(reference) == before:
            original = before
    if (record.get("kind") != "board_replay" or record["stamp_sha256"] != file_digest(root / "stamp.json")
            or record["artifact_sha256"] != study["artifact_sha256"] or file_digest(reference) != original
            or not contract["samples"] or len(record["samples"]) != len(contract["samples"])):
        raise ValueError("板端运行日志、部署包、样本数或完整 ONNX 不一致。")
    session = ort.InferenceSession(str(reference), providers=["CPUExecutionProvider"])
    errors = {o.name: OutputErrors(o.name) for o in session.get_outputs()}
    cls = study["confirmation"].get("classification")
    mismatch, new, rows = [], [], []
    for sample, actual in zip(contract["samples"], record["samples"], strict=True):
        i = sample["sample"]
        if (type(actual["sample"]) is not int or i != actual["sample"]
                or not 1 <= i <= study["splits"]["holdout"]["rows"] or i in rows):
            raise ValueError("板端样本顺序与部署合同不一致。")
        rows.append(i)
        feed = {}
        for port, src in zip(contract["inputs"], sample["inputs"], strict=True):
            raw = np.fromfile(root / src["file"], dtype="<f4").reshape(port["shape"]).astype(port["dtype"])
            name = port["name"]
            attrs = dict(port, layout_ori=port["layout"].lower())
            feed[name] = reference_input(raw, port, attrs, port["mean"], port["std"])
        for name, y, observed in zip(errors, session.run(None, feed), actual["outputs"], strict=True):
            values = observed.get("values")
            if (type(observed.get("elements")) is not int or observed["elements"] != y.size
                    or not isinstance(values, list) or len(values) != y.size or y.size > 1024
                    or any(type(v) not in (int, float) for v in values)):
                raise ValueError("缺少可对照的完整板端输出，当前仅支持每输出不超过 1024 个值。")
            scores = np.asarray(values, dtype=np.float32).reshape(y.shape)
            if not np.isfinite(scores).all() or ("argmax" in observed and (
                    type(observed["argmax"]) is not int or observed["argmax"] != int(np.argmax(scores)))):
                raise ValueError("板端结果非有限值或 argmax 与分数不一致。")
            errors[name].add(y, scores, i)
            if cls and cls["output"] == name:
                pred = int(np.argmax(scores))
                if pred != cls["candidate"][i - 1]:
                    mismatch.append(i)
                if cls["truth"][i - 1] == int(np.argmax(y)) != pred:
                    new.append(i)
    metrics = {name: e.report() for name, e in errors.items()}
    ok = (all(metrics[k]["rmse"] <= limit for k, limit in study["limits"]["rmse"].items())
          and len(new) <= study.get("max_new_errors", 0))
    return {"kind": "board_check", "schema_version": 1, "artifact_sha256": study["artifact_sha256"],
            "stamp_sha256": record["stamp_sha256"], "runtime_sha256": file_digest(result),
            "reference_sha256": original, "outputs": metrics, "samples": rows,
            "full_holdout": len(rows) == study["splits"]["holdout"]["rows"],
            "classification": bool(cls), "class_disagreements": mismatch, "new_errors": new, "passed": ok}


def check_device(package, result, reference, *, output, experiment=None):
    """Record a failed device check even when the user puts the report outside the package."""
    from .deployment import accepted

    root = Path(package)
    if experiment is not None:
        experiment = Path(experiment)
        accepted(experiment)
        if file_digest(experiment / "acceptance.json") != file_digest(root / "acceptance.json"):
            raise ValueError("源实验与部署包的验收戳不同。")
    output = Path(output)
    if output.name == "board-block.json":
        raise ValueError("board-block.json 为板端拒绝记录保留，请指定其他输出文件名。")
    report = verify_replay(root, result, reference)
    if not report["passed"]:
        for target in (root, experiment):
            if target is None or board_blocked(target):
                continue
            write_json_new(target / "board-block.json", report)
    return write_json_new(output, report), report["passed"]


def board_blocked(root):
    marker = Path(root) / "board-block.json"
    return marker.exists() or marker.is_symlink()


def local_check(root, study):
    """Bind any local board result to this exact package and recompute the admission policy."""
    root = Path(root)
    path = root / "board-block.json"
    blocked = board_blocked(root)
    if not blocked:
        path = root / "board-check.json"
    if path.is_symlink() or path.exists() and (not path.is_file() or path.stat().st_size > 16 * 1024 * 1024):
        raise ValueError("板端复核记录路径无效。")
    if not path.exists():
        return None
    report = read_json(path)
    sealed = (root / "stamp.json").is_file()
    contract = read_json(root / ("contract.json" if sealed else "compiler.json"))
    ids = [v["sample"] for v in contract["samples"]] if sealed else report["samples"]
    from .study import _sha256, _uint
    classified = bool(study["confirmation"].get("classification"))
    size = study["splits"]["holdout"]["rows"]
    outputs = report["outputs"]
    reference = contract.get("partition", {}).get("original_sha256", study["model_sha256"])
    allowed = {reference}
    if "patch_sha256" in study:
        from .graph_patch import study_patch
        allowed.add(study_patch(root, study)["original_sha256"])
    def unique_rows(rows):
        return (isinstance(rows, list) and all(_uint(v, 1, size) for v in rows)
                and len(set(rows)) == len(rows))

    if (not (sealed or blocked) or report["kind"] != "board_check" or report["schema_version"] != 1
            or not _sha256(report["stamp_sha256"]) or not _sha256(report["runtime_sha256"])
            or sealed and report["stamp_sha256"] != file_digest(root / "stamp.json")
            or report["artifact_sha256"] != study["artifact_sha256"]
            or report["reference_sha256"] not in allowed or report["samples"] != ids
            or not ids or not unique_rows(report["samples"])
            or report["full_holdout"] is not (len(ids) == size)
            or report.get("classification", classified) is not classified
            or any(not unique_rows(rows) or not set(rows) <= set(ids) or (rows and not classified)
                   for rows in (report["new_errors"], report["class_disagreements"]))
            or set(outputs) != set(study["confirmation"]["holdout"])
            or any(r["name"] != k or type(r["rmse"]) not in (int, float)
                   or not 0 <= r["rmse"] < float("inf") for k, r in outputs.items())):
        raise ValueError("板端复核与部署包、输出或样本编号不一致。")
    passed = (all(outputs[k]["rmse"] <= cap for k, cap in study["limits"]["rmse"].items())
              and len(report["new_errors"]) <= study.get("max_new_errors", 0))
    if report["passed"] is not passed or (blocked and passed):
        raise ValueError("板端复核状态与实测误差或新增错例不符。")
    return dict(report, classification=classified)
