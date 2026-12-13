"""Measure continual learning on labelled classifiers, independent from the MNIST-12 audit.

Only read a local, pinned Keras MNIST archive. Each classifier has its own fit,
calibration, validation and blind subsets. The public test set supplies no
labels or examples. See docs/learning-mnist.md for the predeclared protocol.
"""

import argparse
import hashlib
import json
import math
import re
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from rknn_bridge.assessment import assess
from rknn_bridge.fingerprints import DatasetFingerprints, dataset_signature, file_digest
from rknn_bridge.json_input import canonical_digest, read_json
from rknn_bridge.lab_report import summarize_report
from rknn_bridge.learning import benchmark, corpus, guide, rounds, samples
from rknn_bridge.learning.pool import Pool
from rknn_bridge.learning.store import Store
from rknn_bridge.plan import make_plan
from rknn_bridge.recipe import save_recipe, write_json_new
from rknn_bridge.search import layer_names
from rknn_bridge.study import validate_study
from rknn_bridge.tuning import tune

from .learning_compare import summarize
from .mnist_audit import DATASET

FAMILIES = ("dense", "deep", "fork")
SCALES = (1, 8, 1, 16, 1, 32)
COUNTS = {"fit": 640, "calibration": 32, "validation": 32, "blind": 96}
PARTITIONS = {"train": range(36), "check": range(36, 54), "audit": range(54, 72)}
TOTAL = sum(map(len, PARTITIONS.values()))
SIZE = sum(COUNTS.values())
POLICY = ("first", "minimum")
RMSE = ["scores=0.01"]
GROUPS = {"dense": 3, "deep": 4, "fork": 5}
PUBLIC_RECORD = Path(__file__).resolve().parents[1] / "docs" / "benchmarks" / "learning-mnist.json"
PUBLIC_STEP = PUBLIC_RECORD.with_name("learning-mnist-update.json")


def split(dataset):
    if file_digest(dataset) != DATASET:
        raise ValueError("Expected the Keras MNIST archive used in the existing audit.")
    with np.load(dataset, allow_pickle=False) as data:
        x, y = data["x_train"], data["y_train"]
        # Never read y_test. Remove duplicate pixels as well as duplicate indices.
        seen = {hashlib.sha256(row).digest() for row in data["x_test"]}
    order = np.random.default_rng(2026).permutation(len(x))
    seen.update(hashlib.sha256(x[i]).digest() for i in order[:640])
    indices = []
    for i in order[640:]:
        fingerprint = hashlib.sha256(x[i]).digest()
        if fingerprint not in seen:
            seen.add(fingerprint)
            indices.append(int(i))
        if len(indices) == TOTAL * SIZE:
            break
    if len(indices) != TOTAL * SIZE:
        raise ValueError("Insufficient disjoint inputs.")
    return x, y, np.array(indices).reshape(TOTAL, SIZE)


def layout(seed):
    if not 0 <= seed < TOTAL:
        raise ValueError("Unknown classifier.")
    return {
        "seed": seed,
        "family": FAMILIES[seed % len(FAMILIES)],
        "scale": SCALES[seed // len(FAMILIES) % len(SCALES)],
        "partition": next(k for k, ids in PARTITIONS.items() if seed in ids),
    }


def classifier(seed, x, y):
    """Fit a random-feature ridge classifier, then compensate a controlled channel rescaling."""
    spec = layout(seed)
    family, scale = spec["family"], spec["scale"]
    rng = np.random.default_rng(56007 + seed)
    nodes, initializers = [], {}
    width = 128

    def op(kind, names, output, **attrs):
        nodes.append(helper.make_node(kind, names, [output], **attrs))
        return output

    def gemm(name, source, weights, output):
        initializers[name] = weights
        return op("Gemm", [source, name], output, transB=1)

    def hidden(name, source, features):
        w = rng.standard_normal((width, features.shape[1])) / np.sqrt(features.shape[1])
        projection = gemm(name, source, w, name + "/proj")
        return op("Relu", [projection], name + "/act"), np.maximum(0, features @ w.T)

    flat = op("Flatten", ["image"], "stem/flat", axis=1)
    features = x.reshape(len(x), -1).astype(np.float64) / 255
    source, h = hidden("stem", flat, features)
    if family == "fork":
        right, h2 = hidden("fork", flat, features)
        source = op("Add", [source, right], "body/sum")
        h += h2
    elif family == "deep":
        source, h = hidden("body", source, h)
    w = np.linalg.solve(h.T @ h + 0.1 * np.eye(width), h.T @ np.eye(10)[y])
    index = int(h.max(axis=0).argmax())
    if family == "deep":
        initializers["body"][index] *= scale
    else:
        initializers["stem"][index] *= scale
        if family == "fork":
            initializers["fork"][index] *= scale
    w[index] /= scale
    gemm("out_w", source, w.T, "scores")
    graph = helper.make_graph(
        nodes,
        "mnist_transfer",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 1, 28, 28])],
        [helper.make_tensor_value_info("scores", TensorProto.FLOAT, [1, 10])],
        [numpy_helper.from_array(v.astype(np.float32), k) for k, v in initializers.items()],
    )
    model = helper.make_model(graph, ir_version=7, opset_imports=[helper.make_opsetid("", 11)])
    onnx.checker.check_model(model)
    return model


def _write_once(path, data):
    if path.exists():
        if canonical_digest(read_json(path)) != canonical_digest(data):
            raise ValueError(f"Frozen input or recipe changed: {path.name}")
    else:
        write_json_new(path, data)


def prepare(root, tensors, seed):
    x, y, ids = tensors
    rows = ids[seed]
    folder = root / f"digit-{seed:02}"
    folder.mkdir(exist_ok=True)
    indices = np.split(rows, np.cumsum(list(COUNTS.values()))[:-1])
    weights = classifier(seed, x[indices[0]], y[indices[0]]).SerializeToString()
    path = folder / "model.onnx"
    if path.exists() and path.read_bytes() != weights:
        raise ValueError("Classifier weights changed. Use the original environment.")
    if not path.exists():
        path.write_bytes(weights)
    _write_once(
        folder / "source.json", {**layout(seed), "indices": rows.tolist(), "model": file_digest(path)}
    )
    for name, chosen in zip(COUNTS, indices, strict=True):
        # Blind samples are only materialized after all audit choices are frozen.
        if name in ("calibration", "validation"):
            save_inputs(folder, name, chosen, x, y)
    cal = folder / "calibration.txt"
    if not (folder / "ptq.json").exists():
        plan, _ = make_plan(path, "rk3588", [], cal, mode="ptq")
        save_recipe(folder / "ptq.json", plan, cal)
    return folder


def save_inputs(folder, name, indices, x, y):
    paths = {}
    for i in indices:
        path = f"{name}-{i:05d}.npy"
        target = folder / path
        value = x[i].astype(np.float32)[None, None] / 255
        if not target.exists():
            np.save(target, value, allow_pickle=False)
        elif not np.array_equal(np.load(target, allow_pickle=False), value):
            raise ValueError("Stored pixels changed.")
        paths[path] = int(y[i])
    manifest = folder / f"{name}.txt"
    payload = ("\n".join(paths) + "\n").encode("ascii")
    if manifest.exists() and manifest.read_bytes() != payload:
        raise ValueError("Stored manifest changed.")
    if not manifest.exists():
        manifest.write_bytes(payload)
    if name == "blind":
        _write_once(folder / "labels.json", {"schema_version": 1, "output": "scores", "labels": paths})


def _source(folder, name):
    # The inputs are exact float32 NPY files with no transform or re-encoding.
    manifest = (folder / (name + ".txt")).read_text(encoding="ascii").splitlines()
    if (
        len(manifest) != COUNTS[name]
        or len(set(manifest)) != len(manifest)
        or not all(re.fullmatch(name + r"-\d{5}\.npy", path) for path in manifest)
    ):
        raise ValueError("Unexpected sample manifest.")
    rows = [[folder / path] for path in manifest]
    return dataset_signature(DatasetFingerprints().rows(rows))


def _validate(folder, study, budget):
    if (
        study["model_sha256"] != file_digest(folder / "model.onnx")
        or study["budget"] != budget
        or study["strategy"] != "sensitivity"
        or study["limits"] != {"rmse": {"scores": 0.01}, "fp16_groups": 2, "bytes": None}
        or study["splits"]
        != {
            name: {"rows": COUNTS[name], "sha256": _source(folder, name)}
            for name in ("calibration", "validation")
        }
        or any("error" in t for t in study["trials"])
    ):
        raise ValueError("Incomplete study or different classifier, inputs or budget.")
    samples.observation(study)


def search(folder, dest, budget, store=None, pool=None):
    path = dest / "study.json"
    if path.exists():
        study = validate_study(read_json(path))
    else:
        study = tune(
            folder / "ptq.json",
            folder / "validation.txt",
            dest,
            max_rmse=RMSE,
            budget=budget,
            max_fp16_groups=2,
            learning_store=store,
            learning_pool=pool,
        )
    _validate(folder, study, budget)
    return study


def run_design(dataset, root):
    tensors = split(dataset)
    root.mkdir(parents=True, exist_ok=True)
    protocol = {
        "archive": DATASET,
        "rows": COUNTS,
        "partitions": {k: list(v) for k, v in PARTITIONS.items()},
        "families": list(FAMILIES),
        "scales": list(SCALES),
        "permutation": 2026,
        "width": 128,
        "indices_sha256": canonical_digest(tensors[2].tolist()),
        "selection": list(POLICY),
        "budget": "all singles and exactly one pair per arm on audit",
    }
    _write_once(root / "protocol.json", protocol)
    return tensors


def collect(dataset, root):
    tensors = run_design(dataset, root)
    for k in ("train", "check"):
        for seed in PARTITIONS[k]:
            folder = prepare(root, tensors, seed)
            result = search(folder, folder / "search", 16)
            rows = list(samples.pairs(samples.observation(result)))
            n = GROUPS[layout(seed)["family"]]
            if (
                len(result["groups"]) != n
                or len(rows) != math.comb(n, 2)
                or any(row.label is None for row in rows)
            ):
                raise ValueError("Incomplete pair measurements.")
            print(seed, layout(seed)["family"], len(result["groups"]), len(rows), flush=True)


def freeze(folder, version, seed):
    """Check the identical single-group prefix and freeze two selection rules."""
    control, guided = folder / "sensitivity", folder / ("rank-" + version)
    a, b = [validate_study(read_json(d / "study.json")) for d in (control, guided)]
    for record in (a, b):
        _validate(folder, record, GROUPS[layout(seed)["family"]] + 2)
    if "guidance" in a or samples.control(samples.observation(a)) != tuple(a["trials"][-1]["groups"]):
        raise ValueError("Invalid sensitivity control.")
    rows = [samples.observation(record) for record in (a, b)]
    for d in rows:
        d["trials"].pop()
    if (
        rows[0] != rows[1]
        or a["budget"] != b["budget"]
        or a["limits"] != b["limits"]
        or a["groups"] != b["groups"]
    ):
        raise ValueError("The two strategies must start from identical measured data.")
    advice = guide.outcome(b)
    if advice["status"] == "used":
        if advice["version"] != version or advice["default"] != a["trials"][-1]["groups"]:
            raise ValueError("Active adapter or control changed.")
    elif advice.get("reason") != "unseen" or b["trials"][-1]["groups"] != a["trials"][-1]["groups"]:
        raise ValueError("Unexpected model failure or fallback.")

    def choice(study, directory):
        info = summarize(study)
        trials = study["trials"]
        best = min(trials, key=lambda t: (t["rmse"]["scores"], t["id"]))
        for name, row in (("first", trials[-1]), ("minimum", best)):
            expected = {
                "schema_version": 1,
                "model": "../model.onnx",
                "dataset": "../calibration.txt",
                "target": "rk3588",
                "quant_mode": "ptq",
            }
            if row["groups"]:
                expected.update(
                    quant_mode="hybrid", keep_layers=layer_names(study["groups"], row["groups"])
                )
            recipe = directory / (row["id"] + ".json")
            if read_json(recipe) != expected:
                raise ValueError("Deployment recipe does not match the measured selection.")
            info[name] = {
                "id": row["id"],
                "groups": row["groups"],
                "recipe_sha256": file_digest(recipe),
            }
        return info

    return {
        **layout(seed),
        "model_sha256": a["model_sha256"],
        "budget": a["budget"],
        "advice": advice["status"],
        "sensitivity": choice(a, control),
        "guided": choice(b, guided),
    }


def rank(dataset, root, store):
    tensors = run_design(dataset, root)
    db = Store(store)
    active = db.current()
    if not active:
        raise ValueError("An accepted local adapter must be active.")
    version, _, digest = active
    if any(root.glob("digit-*/blind.txt")) and not (root / ("frozen-" + version + ".json")).is_file():
        raise ValueError("Blind inputs have already been revealed. Do not add a post-hoc policy.")
    records = db.read()["dataset"]
    seen = {k for d in records.values() for item in d.values() for k in samples.scope(item)}
    old_prompts = {
        p.key
        for d in records.values()
        for item in d.values()
        for p in samples.pairs(item)
        if p.label is not None
    }
    plans = []
    with ExitStack() as stack:
        pool = Pool()
        stack.callback(pool.release)
        for seed in PARTITIONS["audit"]:
            folder = prepare(root, tensors, seed)
            n = GROUPS[layout(seed)["family"]]
            reference = search(folder, folder / "sensitivity", n + 2)
            data = samples.observation(reference)
            if samples.scope(data) & seen or any(e.key in old_prompts for e in samples.pairs(data)):
                raise ValueError("Audit observations overlap the learning store.")
            if len(reference["groups"]) != n:
                raise ValueError("Unexpected grouping. Stop before using any blind samples.")
            seen.update(samples.scope(data))
            search(folder, folder / ("rank-" + version), n + 2, store, pool)
            plans.append(freeze(folder, version, seed))
            print("rank", seed, flush=True)
    if db.current() != active:
        raise ValueError("Active model changed.")
    _write_once(
        root / ("frozen-" + version + ".json"),
        {
            "version": version,
            "adapter_sha256": digest,
            "protocol": file_digest(root / "protocol.json"),
            "plans": plans,
        },
    )


def _blind(folder, version, plan, policy):
    a = folder / "sensitivity" / (plan["sensitivity"][policy]["id"] + ".json")
    b = folder / ("rank-" + version) / (plan["guided"][policy]["id"] + ".json")
    report_path = folder / ("paired-" + version + "-" + policy + ".json")
    if not report_path.exists():
        report = assess(b, folder / "blind.txt", against=a, class_labels=folder / "labels.json")
        write_json_new(report_path, report)
    result = read_json(report_path)
    summarize_report(result)
    labels = result["classification"]
    calibration = _source(folder, "calibration")
    if result["validation_tensors_sha256"] != _source(folder, "blind"):
        raise ValueError("Recorded evaluation used different blind pixels.")
    for name, recipe in (("baseline", a), ("candidate", b)):
        record = result[name]
        settings = record["settings"]
        requested = read_json(recipe)
        if (
            record["calibration_content_sha256"] != calibration
            or settings["quant_mode"] != requested["quant_mode"]
            or settings.get("hybrid_layers", []) != requested.get("keep_layers", [])
            or settings["version"] != samples.SDK_VERSION
            or settings["target"] != samples.TARGET
        ):
            raise ValueError("Evaluated settings differ from the frozen recipe.")
    if result["model_sha256"] != plan["model_sha256"] or any(
        result[k]["samples"] != COUNTS["blind"] or result[k]["validation_rows_matching_calibration_tensors"]
        for k in ("candidate", "baseline")
    ):
        raise ValueError("Model or independent sample set changed.")
    return {
        "input_sha256": result["validation_tensors_sha256"],
        "rmse": {
            arm: result[k]["outputs"][0]["rmse"]
            for arm, k in (("sensitivity", "baseline"), ("guided", "candidate"))
        },
        "predictions": {
            arm: labels[k]
            for arm, k in (
                ("truth", "truth"),
                ("float", "reference"),
                ("sensitivity", "baseline"),
                ("guided", "candidate"),
            )
        },
    }


def blind(dataset, root, version):
    if not re.fullmatch("[a-f0-9]{24}", version):
        raise ValueError("Expected the frozen adapter id.")
    tensors = run_design(dataset, root)
    spec = read_json(root / ("frozen-" + version + ".json"))
    if spec["version"] != version or spec["protocol"] != file_digest(root / "protocol.json"):
        raise ValueError("Frozen experiment mismatch.")
    frozen = []
    for seed in PARTITIONS["audit"]:
        folder = prepare(root, tensors, seed)
        frozen.append(freeze(folder, version, seed))
    if canonical_digest(frozen) != canonical_digest(spec["plans"]):
        raise ValueError("Validation choices changed.")
    measurements = []
    for entry in frozen:
        seed = entry["seed"]
        folder = root / f"digit-{seed:02}"
        x, y, ids = tensors
        idx = ids[seed][-COUNTS["blind"] :]
        save_inputs(folder, "blind", idx, x, y)
        tests = {policy: _blind(folder, version, entry, policy) for policy in POLICY}
        if any(row["predictions"]["truth"] != y[idx].tolist() for row in tests.values()) or (
            tests["first"]["input_sha256"] != tests["minimum"]["input_sha256"]
            or tests["first"]["predictions"]["float"] != tests["minimum"]["predictions"]["float"]
        ):
            raise ValueError("Labels, samples or float references changed.")
        measurements.append({**entry, "blind": tests})
        print("blind", seed, flush=True)
    _write_once(
        root / ("measured-" + version + ".json"),
        {
            "version": version,
            "adapter_sha256": spec["adapter_sha256"],
            "rows": measurements,
        },
    )


def _counts(truth, reference, sensitivity, guided):
    result = {
        "samples": 0,
        "float_correct": 0,
        "sensitivity_correct": 0,
        "guided_correct": 0,
        "sensitivity_new": 0,
        "guided_new": 0,
        "gained": 0,
        "lost": 0,
        "disagreements": 0,
    }
    for y, f, a, b in zip(truth, reference, sensitivity, guided, strict=True):
        if any(type(k) is not int or not 0 <= k < 10 for k in (y, f, a, b)):
            raise ValueError("Expected a digit per class prediction.")
        result["samples"] += 1
        result["float_correct"] += int(y == f)
        result["sensitivity_correct"] += int(y == a)
        result["guided_correct"] += int(y == b)
        result["sensitivity_new"] += int(y == f and y != a)
        result["guided_new"] += int(y == f and y != b)
        result["gained"] += int(y != a and y == b)
        result["lost"] += int(y == a and y != b)
        result["disagreements"] += int(a != b)
    return result


def report_row(row):
    """Share measurements and aggregate class counts, no image content or file paths."""
    seed = row["seed"]
    if any(row[key] != v for key, v in layout(seed).items()) or seed not in PARTITIONS["audit"]:
        raise ValueError("Protocol assignment changed.")
    detail = {}
    for policy in POLICY:
        trial = row["blind"][policy]
        labels = trial["predictions"]
        counts = _counts(labels["truth"], labels["float"], labels["sensitivity"], labels["guided"])
        if counts["samples"] != COUNTS["blind"]:
            raise ValueError("Missing blind results.")
        detail[policy] = {"rmse": trial["rmse"], "counts": counts}
    return {
        **layout(seed),
        "budget": row["budget"],
        "model_sha256": row["model_sha256"],
        "input_sha256": row["blind"]["first"]["input_sha256"],
        "advice": row["advice"],
        "validation": {
            name: {key: row[name][key] for key in ("hit", "gain", "pair", "rmse", "best_rmse")}
            for name in ("sensitivity", "guided")
        },
        "blind": detail,
    }


def aggregate(rows):
    """First-pair selection and downstream quality remain separate measurements."""
    if not rows:
        raise ValueError("An empty cohort is not an experiment.")
    summary = {
        "models": len(rows),
        "budget_each": sum(x["budget"] for x in rows),
        "used": sum(x["advice"] == "used" for x in rows),
        "changed": sum(
            x["validation"]["guided"]["pair"] != x["validation"]["sensitivity"]["pair"] for x in rows
        ),
        "hits": {
            name: sum(x["validation"][name]["hit"] for x in rows) for name in ("sensitivity", "guided")
        },
    }
    for policy in POLICY:
        data = [r["blind"][policy] for r in rows]
        counts = {k: sum(r["counts"][k] for r in data) for k in data[0]["counts"]}
        if counts["guided_correct"] - counts["sensitivity_correct"] != counts["gained"] - counts["lost"]:
            raise ValueError("Inconsistent class counts.")
        delta = [np.sign(m["rmse"]["guided"] - m["rmse"]["sensitivity"]) for m in data]
        summary[policy] = {
            "counts": counts,
            "mean_rmse": {
                # The built-in float sum changed between supported Python versions.
                # Use one accumulation algorithm so exact offline replay is portable.
                arm: math.fsum(m["rmse"][arm] for m in data) / len(data)
                for arm in ("sensitivity", "guided")
            },
            "error": {name: delta.count(k) for k, name in enumerate(("lower", "same", "higher"), start=-1)},
        }
    return summary


def summary(rows):
    if [r["seed"] for r in rows] != list(PARTITIONS["audit"]):
        raise ValueError("All planned graphs must be included exactly once.")
    for name in ("model_sha256", "input_sha256"):
        if len({row[name] for row in rows}) != len(rows) or not all(
            samples.SHA.fullmatch(row[name]) for row in rows
        ):
            raise ValueError("Repeated audit graph or blind set.")
    for row in rows:
        group_count = GROUPS[row["family"]]
        if (
            any(row[k] != x for k, x in layout(row["seed"]).items())
            or row["budget"] != group_count + 2
            or row["advice"] not in ("used", "fallback")
        ):
            raise ValueError("Incorrect assignment, budget or strategy.")
        for selection in row["validation"].values():
            pair = selection["pair"]
            if (
                len(pair) != 2
                or not 0 <= pair[0] < pair[1] < group_count
                or selection["hit"] not in (0, 1)
                or not 0 <= selection["best_rmse"] <= selection["rmse"]
                or not math.isfinite(selection["gain"])
                or selection["gain"] > 1
                or (
                    abs(selection["gain"] - samples.GAIN) > 1e-12
                    and bool(selection["hit"]) != (selection["gain"] >= samples.GAIN)
                )
            ):
                raise ValueError("Invalid branch choice or benefit label.")
        for policy in POLICY:
            trial = row["blind"][policy]
            c = trial["counts"]
            if (
                c["samples"] != COUNTS["blind"]
                or any(type(n) is not int or not 0 <= n <= c["samples"] for n in c.values())
                or c["disagreements"] < c["gained"] + c["lost"]
                or c["guided_correct"] - c["sensitivity_correct"] != c["gained"] - c["lost"]
                or max(c["sensitivity_new"], c["guided_new"]) > c["float_correct"]
                or c["float_correct"] != row["blind"]["first"]["counts"]["float_correct"]
                or any(not math.isfinite(x) or x < 0 for x in trial["rmse"].values())
            ):
                raise ValueError("Invalid paired measurements.")
    return {
        "all": aggregate(rows),
        "regular": aggregate([x for x in rows if x["scale"] == 1]),
        "stress": aggregate([x for x in rows if x["scale"] > 1]),
    }


def export(root, version):
    if not re.fullmatch("[a-f0-9]{24}", version):
        raise ValueError("Expected a frozen version.")
    measured = read_json(root / ("measured-" + version + ".json"))
    frozen = read_json(root / ("frozen-" + version + ".json"))
    if (
        measured["version"] != version
        or measured["adapter_sha256"] != frozen["adapter_sha256"]
        or frozen["protocol"] != file_digest(root / "protocol.json")
        or [{k: v for k, v in row.items() if k != "blind"} for row in measured["rows"]] != frozen["plans"]
    ):
        raise ValueError("Measured trials differ from the frozen choices.")
    rows = [report_row(r) for r in measured["rows"]]
    exported = {
        "protocol": read_json(root / "protocol.json"),
        "adapter_sha256": measured["adapter_sha256"],
        "rows": rows,
        "summary": summary(rows),
    }
    _write_once(root / ("summary-" + version + ".json"), exported)
    return exported["summary"]


def verify_update(path=PUBLIC_STEP):
    """Check the three-round public replay, including the exact parent training snapshots."""
    payload = read_json(path)
    case = benchmark.replay()
    if canonical_digest(payload) != "4478832f63c7d5cad8f00aaa023fae0f207610f6f05b44f562eb264cc4079796":
        raise ValueError("Public training records changed.")
    additions = [(bank, d) for bank in corpus.PARTS for d in payload["extra"][bank]]
    dataset = corpus.extend(case["observations"], additions)
    previous_checks = []
    parent = ""
    parent_train = None
    # Training metadata changed after the first two recorded runs. Their GGUF files,
    # per-prompt scores, evaluation and evidence were reproduced without changes.
    reports = [
        {**old, "training": training}
        for old, training in zip(case["rounds"], payload["prior_training"], strict=True)
    ]
    for i, item in enumerate([*reports, payload["round"]]):
        if i < 2:
            item = {**item, "parent": parent}
        if item["parent"] != parent or item["training"].get("parent_training") != parent_train:
            raise ValueError("Unexpected active parent in public replay.")
        evaluation = rounds.verify(dataset, item, previous_checks)
        previous_checks = item["data"]["check"]
        if evaluation["passed"]:
            parent = canonical_digest(item)[:24]
            parent_train = item["data"]["train"]
    if payload["round"]["data"] != corpus.manifest(dataset):
        raise ValueError("Not all planned training or check observations were included.")
    return evaluation


def verify(path=PUBLIC_RECORD):
    """Recompute summary tables from saved per-graph measurements without inferring new logits."""
    data = read_json(path)
    protocol = data["protocol"]
    if (
        protocol["archive"] != DATASET
        or protocol["rows"] != COUNTS
        or protocol["partitions"] != {k: list(v) for k, v in PARTITIONS.items()}
        or protocol["families"] != list(FAMILIES)
        or protocol["scales"] != list(SCALES)
        or protocol["selection"] != list(POLICY)
        or not samples.SHA.fullmatch(data["adapter_sha256"])
    ):
        raise ValueError("Not the predeclared labelled transfer design.")
    rebuilt = summary(data["rows"])
    if canonical_digest(rebuilt) != canonical_digest(data["summary"]):
        raise ValueError("Published totals differ from the measured graph records.")
    return rebuilt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("collect", "rank", "blind", "summary", "verify"))
    parser.add_argument("-o", "--output", type=Path, help="Experiment directory for local compilation")
    parser.add_argument("--dataset", type=Path, help="Local Keras mnist.npz")
    parser.add_argument("--store", type=Path, help="Local learning store with a frozen active version")
    parser.add_argument("--version", help="Version recorded by rank")
    args = parser.parse_args()
    if args.action == "verify":
        print(json.dumps({"update": verify_update(), "blind": verify()}, indent=2, ensure_ascii=False))
        return
    if not args.output:
        parser.error("Choose --output for the local experiment.")
    if args.action != "summary" and not args.dataset:
        parser.error("A local --dataset is required.")
    if args.action in ("blind", "summary") and not args.version:
        parser.error("Use the exact --version recorded by rank.")
    if args.action == "collect":
        collect(args.dataset, args.output)
    elif args.action == "rank":
        if not args.store:
            parser.error("Supply --store with the active adapter.")
        rank(args.dataset, args.output, args.store)
        print("Frozen", Store(args.store).current()[0])
    elif args.action == "blind":
        blind(args.dataset, args.output, args.version)
    else:
        print(json.dumps(export(args.output, args.version), indent=2))


if __name__ == "__main__":
    main()
