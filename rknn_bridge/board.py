"""Bind a diagnostic board replay to exact one-based rows of a PC evaluation."""

import base64
import binascii
import csv
import hashlib
from functools import lru_cache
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


def probe(recipe, manifest, output, samples=None, *, report=None, resize=False, fallback_layout=None,
          all_samples=False):
    from .deployment import directory
    plan, _ = read_recipe(recipe)
    rows = read_dataset(Path(manifest).resolve(), len(plan["inputs"]))
    if all_samples and samples is not None:
        raise ValueError("全量探针不能同时指定样本编号。")
    if all_samples:
        samples = range(1, len(rows) + 1)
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
        with directory(output) as staging:
            doc = {"schema_version": 1, "model_sha256": model_hash, "validation_tensors_sha256": signature,
                   "inputs": inputs, "outputs": [o["name"] for o in plan["outputs"]],
                   "samples": [store_sample(staging, i, tensors[i - 1]) for i in samples]}
            write_json_new(staging / "probe.json", doc)
        return output / "probe.json"


def board_metrics(rows, total, classes, methods):
    """Count matched predictions on their original one-based manifest positions."""
    from .classification import new_errors
    from .rankings import check_pair

    ids = [r["sample"] for r in rows]
    if (not ids or type(total) is not int or type(classes) is not int or classes < 2
            or any(type(i) is not int or not 1 <= i <= total for i in ids) or len(set(ids)) != len(ids)
            or set(methods) not in ({"candidate"}, {"candidate", "baseline"})):
        raise ValueError("板端对照覆盖范围、类别或方案不合法。")

    def scores(key, stage=None):
        values = [r[key][stage] if stage else r[key] for r in rows]
        if any(type(v) is not int or not 0 <= v < classes for v in values):
            raise ValueError("板端对照类别无效。")
        return values

    truth, reference = scores("truth"), scores("float")
    result = {"samples": len(rows), "total": total, "classes": classes, "full": len(rows) == total,
              "float_correct": sum(y == a for y, a in zip(truth, reference))}
    for key in methods:
        sim, board = scores(key, "simulator"), scores(key, "board")
        if any(r[key]["same"] is not (a == b) for r, a, b in zip(rows, sim, board)):
            raise ValueError("板端与模拟器的类别差异标记不一致。")
        result[key] = {"disagreements": [i for i, a, b in zip(ids, sim, board) if a != b]}
        for label, values in (("simulator", sim), ("board", board)):
            new = new_errors(dict(truth=truth, reference=reference, candidate=values))
            for group in [new, *new["pairs"]]:
                group["samples"] = [ids[i - 1] for i in group["samples"]]
            correct = sum(y == b for y, b in zip(truth, values))
            measured, ties = 0, []
            for row, predicted in zip(rows, values):
                pair = row[key].get("scores", {}).get(label)
                if pair is not None:
                    measured += 1
                    if check_pair(pair, predicted, classes):
                        ties.append(row["sample"])
            result[key][label] = {"correct": correct, "top1": correct / len(rows), "new_errors": new,
                                  "scores_measured": measured, "top1_ties": ties,
                                  "rescued": [i for i, y, a, b in zip(ids, truth, reference, values) if a != y == b]}
    return result


def board_gate(metrics, verified, limit, max_top1_ties=None):
    if (limit is None and max_top1_ties is None
            or any(x is not None and (type(x) is not int or x < 0) for x in (limit, max_top1_ties))):
        raise ValueError("板端新增错例或最高分并列上限须为非负整数。")
    failures = []
    if not metrics["full"]:
        failures.append("partial_probe")
    if not verified or not all(v is True for v in verified.values()):
        failures.append("unverified_artifact")
    current = metrics["candidate"]["board"]
    if limit is not None and current["new_errors"]["count"] > limit:
        failures.append("new_errors")
    if max_top1_ties is not None:
        if current["scores_measured"] != metrics["samples"]:
            failures.append("missing_scores")
        elif len(current["top1_ties"]) > max_top1_ties:
            failures.append("top1_ties")
    return {"max_new_errors": limit, "max_top1_ties": max_top1_ties, "failures": failures,
            "passed": not failures}


PUBLIC_HEADER = ["record", "sample", "truth", "float", "pc", "board", "ptq_pc", "ptq_board"]
PUBLIC_HEADER += [f"{k}_{field}" for k in ("pc", "board", "ptq_pc", "ptq_board")
                  for field in ("first_score", "second", "second_score")]


@lru_cache(maxsize=2)
def _public_table(key, digest):
    """Only the shipped CSV is addressable, never a path from an imported record."""
    path = Path(__file__).with_name("lab_board.csv")
    if key not in ("mnist", "stress") or file_digest(path) != digest:
        raise ValueError("内置板端样本表缺失或哈希不一致。")
    with path.open(encoding="ascii", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != PUBLIC_HEADER:
            raise ValueError("板端样本表缺少逐例对照列。")
        rows = []
        for row in reader:
            if len(row) != len(PUBLIC_HEADER) or row[0] not in ("mnist", "stress"):
                raise ValueError("板端样本表记录不完整或来源无效。")
            if row[0] == key:
                values = tuple((float(row[i]), int(row[i + 1]), float(row[i + 2])) for i in range(8, 20, 3))
                rows.append((tuple(map(int, row[1:8])), values))
        return tuple(rows)


def board_rows(record, ids=None):
    if "table_sha256" not in record:
        return [r for r in record["rows"] if not ids or r["sample"] in ids]
    rows = []
    for (i, y, fp, pc, device, a, b), scores in _public_table(record["table_id"], record["table_sha256"]):
        if not ids or i in ids:
            row = {"sample": i, "truth": y, "float": fp}
            for key, left, right, start in (("candidate", pc, device, 0), ("baseline", a, b, 2)):
                row[key] = {"simulator": left, "board": right, "same": left == right,
                            "scores": {"simulator": [left, *scores[start]], "board": [right, *scores[start + 1]]}}
            rows.append(row)
    return rows


def ranking_preview(row):
    """Limit what the workbench sees to the selected sample and verified pairs."""
    return {"sample": row["sample"], "truth": row["truth"], "float": row["float"],
            "methods": {key: {side: pair for side, pair in row[key].get("scores", {}).items()
                              if side in ("simulator", "board") and pair is not None}
                        for key in ("candidate", "baseline") if key in row}}


def classification_panel(fact):
    m = fact["metrics"]
    candidate = m["candidate"]
    selected = set()
    changed = sorted({i for key in fact["ports"] for i in m[key]["disagreements"]})
    for key in fact["ports"]:
        for side in ("simulator", "board"):
            scores = m[key][side]
            selected.update(scores["new_errors"]["samples"] + scores["rescued"] + scores["top1_ties"])
    ids = list(dict.fromkeys(changed + sorted(selected)))[:12]
    previews = {r["sample"]: ranking_preview(r) for r in board_rows(fact, set(ids))} if ids else {}
    live = candidate["board"]
    caption = (f"覆盖 {m['samples']}/{m['total']} 个样本。候选在模拟器答对 {candidate['simulator']['correct']} 个，"
               f"板上答对 {live['correct']} 个，相对浮点新增 {live['new_errors']['count']} 个错例。")
    if live["scores_measured"] == m["samples"]:
        caption += f"板端最高分并列 {len(live['top1_ties'])} 例。"
    if "passed" in fact:
        caption += "板端门禁通过。" if fact["passed"] else "板端门禁未通过。"
    return {"total": m["total"], "full": m["full"], "changed": changed[:12], "caption": caption,
            "baseline": "PTQ" if fact.get("methods", {}).get("baseline") == "ptq" else "基线",
            "examples": [previews[i] for i in ids]}


def validate_comparison(record, *, bundled=False):
    """Recompute the counts and gate instead of trusting the stored decision."""
    if (record.get("kind") != "board" or record.get("schema_version") != 1
            or ("table_sha256" in record) is not bundled):
        raise ValueError("不支持的板端分类记录。")
    raw = record.get("metrics")
    if not raw:
        if bundled or {"passed", "failures", "max_new_errors", "max_top1_ties"}.intersection(record):
            raise ValueError("板端分类门禁缺少统计记录。")
        return record  # Earlier diagnostic reports have no coverage claim.
    from .json_input import canonical_digest
    verified = record["artifact_verified"]
    metrics = board_metrics(board_rows(record), raw["total"], raw["classes"], record["ports"])
    if (canonical_digest(metrics) != canonical_digest(raw) or set(verified) != set(record["ports"])
            or record["all_match"] is not all(not metrics[k]["disagreements"] for k in record["ports"])):
        raise ValueError("板端统计与逐样本分类结果不一致。")
    if "max_new_errors" in record:
        gate = board_gate(metrics, verified, record["max_new_errors"], record.get("max_top1_ties"))
        if record["passed"] is not gate["passed"] or record["failures"] != gate["failures"]:
            raise ValueError("板端错例门禁与逐样本结果不一致。")
    elif "passed" in record or "failures" in record or "max_top1_ties" in record:
        raise ValueError("板端分类门禁缺少上限。")
    return record


def compare_board(report, plan, candidate, baseline=None, *, max_new_errors=None, top2_dir=None, max_top1_ties=None):
    from .classification import summarize
    from .deployment import reconcile
    from .rankings import read_top2
    from .sdk_evaluate import top_two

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
                or any(type(r["sample"]) is not int for r in result["samples"])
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
        ranks = read_top2(top2_dir, name, src) if top2_dir is not None else None
        for item, row in zip(table, result["samples"], strict=True):
            actual = row["outputs"][output]
            board = actual["argmax"]
            values = actual.get("values")
            if (type(actual["elements"]) is not int or actual["elements"] != cls["classes"]
                    or type(board) is not int or not 0 <= board < cls["classes"]
                    or ("values" in actual and (not isinstance(values, list) or len(values) != cls["classes"]
                        or any(type(v) not in (int, float) for v in values)
                        or not np.isfinite(values).all() or int(np.argmax(values)) != board))):
                raise ValueError("板端分类输出与类别合同不一致。")
            simulated = cls[name][item["sample"] - 1]
            scores = {}
            if "values" in actual:
                scores["board"] = top_two(values)
            if ranks is not None:
                scores["simulator"] = ranks[item["sample"] - 1]
            item[name] = {"simulator": simulated, "board": board, "same": board == simulated, "scores": scores}
    metrics = board_metrics(table, len(cls["truth"]), cls["classes"], inferred)
    gate = {} if max_new_errors is None and max_top1_ties is None else board_gate(
        metrics, bound, max_new_errors, max_top1_ties)
    return {"kind": "board", "schema_version": 1, "model_sha256": src["model_sha256"],
            "metrics": metrics, "methods": {k: src[k].get("settings", {}).get("quant_mode", "unknown")
                                           for k in inferred}, **gate,
            "runtime_sha256": {k: file_digest(v) for k, v in (("candidate", candidate), ("baseline", baseline)) if v},
            "report_sha256": file_digest(report), "probe_sha256": file_digest(plan), "artifact_verified": bound,
            "ports": {k: {key: r[key] for key in ("api", "driver", "artifact_sha256", "inputs", "outputs")}
                      for k, r in inferred.items()},
            "simulator_new_errors": checked["new_errors"]["samples"], "source_inputs": probe_doc["inputs"],
            "rows": table, "all_match": all(item[k]["same"] for item in table for k in inferred)}


MAX_PACKED_OUTPUT = 32 * 1024 * 1024


def _scores(observed, shape, available):
    """Read either the original JSON scores or a bounded little-endian feature map."""
    from math import prod

    count = prod(shape)
    if (not isinstance(observed, dict) or type(observed.get("elements")) is not int
            or observed["elements"] != count or count < 1):
        raise ValueError("板端输出元素数与 ONNX 不一致。")
    if count <= 1024:
        values = observed.get("values")
        if (not isinstance(values, list) or len(values) != count
                or any(type(v) not in (int, float) for v in values)
                or "f32le_base64" in observed or "f32le_sha256" in observed):
            raise ValueError("板端输出缺少完整分数或存在多个值来源。")
        scores = np.asarray(values, dtype=np.float32)
    else:
        encoded = observed.get("f32le_base64")
        length = count * 4
        if (length > available or not isinstance(encoded, str) or len(encoded) != 4 * ((length + 2) // 3)
                or "values" in observed or "argmax" not in observed):
            raise ValueError("缺少有效的大张量输出或总量超过 32 MiB。请使用新版运行器并减少复核样本。")
        try:
            raw = base64.b64decode(encoded, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise ValueError("板端输出编码损坏。") from exc
        if (len(raw) != length or hashlib.sha256(raw).hexdigest() != observed.get("f32le_sha256")
                or base64.b64encode(raw).decode("ascii") != encoded):
            raise ValueError("板端输出的长度、编码或 SHA-256 校验失败。")
        scores = np.frombuffer(raw, dtype="<f4")
        available -= length
    if not np.isfinite(scores).all() or ("argmax" in observed and (
            type(observed["argmax"]) is not int or observed["argmax"] != int(np.argmax(scores)))):
        raise ValueError("板端结果非有限值或 argmax 与分数不一致。")
    return scores.reshape(shape), available


def verify_replay(package, result, reference):
    """Compare a native replay with CPU execution on exactly the packaged tensors."""
    import onnxruntime as ort
    from .deployment import accepted, verify_package
    from .sdk_evaluate import OutputErrors, reference_input
    from .study import _sha256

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
            or "runner_sha256" in record and not _sha256(record["runner_sha256"])
            or record["artifact_sha256"] != study["artifact_sha256"] or file_digest(reference) != original
            or not contract["samples"] or len(record["samples"]) != len(contract["samples"])):
        raise ValueError("板端运行日志、部署包、样本数或完整 ONNX 不一致。")
    session = ort.InferenceSession(str(reference), providers=["CPUExecutionProvider"])
    errors = {o.name: OutputErrors(o.name) for o in session.get_outputs()}
    cls = study["confirmation"].get("classification")
    mismatch, new, rows = [], [], []
    remaining = MAX_PACKED_OUTPUT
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
            scores, remaining = _scores(observed, y.shape, remaining)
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
            **({"runner_sha256": record["runner_sha256"]} if "runner_sha256" in record else {}),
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
            or "runner_sha256" in report and not _sha256(report["runner_sha256"])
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
