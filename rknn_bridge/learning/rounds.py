"""Immutable adapter receipts. All scores must replay before use or promotion."""

import hashlib
from pathlib import Path

from ..json_input import canonical_digest
from . import corpus, evaluation, features, head, models, runtime, samples, selection


def template_digest(spec=models.DEFAULT):
    """Bind versions to the actual prompt transformation and target, not to a filesystem path."""
    base = {"bytes": 100, "rmse": [0.1234567]}
    row = {"bytes": 111, "rmse": [0.111111]}
    summary = samples._summary(base, row, {"ops": ["mm", "shape"], "count": 3})
    return canonical_digest(
        [
            samples.VERSION,
            models.render(samples._prompt(3, base, [summary, summary]), spec),
            samples.ROLES,
            samples.GAIN,
            features.FEATURE_VERSION,
            *([] if spec == models.DEFAULT else [spec.record(), "rank-v1"]),
        ]
    )


def _check_manifest(dataset, manifest):
    if (
        not isinstance(manifest, dict)
        or set(manifest) != set(corpus.PARTS)
        or any(
            not isinstance(manifest[p], list)
            or any(not isinstance(k, str) or k not in dataset[p] for k in manifest[p])
            or manifest[p] != sorted(set(manifest[p]))
            for p in corpus.PARTS
        )
    ):
        raise ValueError("找不到本轮使用的数据快照。")


def _check_scope(train, check, fresh, scores, parent, previous_support):
    overall = evaluation.grade(train, check, scores, bool(parent), previous_support)
    new = None
    if fresh:
        subset = {k: check.records[k] for k in fresh}
        independent = corpus.split({"train": train.records, "check": subset})[1]
        try:
            corpus.sufficient(train, independent)
        except ValueError:
            pass
        else:
            new = evaluation.grade(
                train,
                independent,
                {k: scores[k] for k in independent.examples},
                bool(parent),
                previous_support,
            )
    passed = overall["passed"] and new is not None and new["passed"]
    return {
        "passed": passed,
        "overall": overall,
        "fresh": new,
        "train": train.counts,
        "check": check.counts,
    }


def fresh_ids(check, previous):
    """Shared tensors, prompts and transitive links to old tests are never fresh."""
    if not previous:
        return sorted(check.records)
    scopes = {
        h: samples.scope(data) | {check.examples[k].key for k in check.by_graph[h].values()}
        for h, data in check.records.items()
    }
    known = set()
    for h in previous:
        known.update(scopes[h])
    fresh = set(check.records) - set(previous)
    while True:
        related = {h for h in fresh if scopes[h] & known}
        if not related:
            break
        for h in related:
            known.update(scopes[h])
        fresh -= related
    return sorted(fresh)


def receipt(
    dataset, *, parent, measured, adapter_sha, signature, training, previous_checks, spec=models.DEFAULT
):
    train, check = corpus.split(dataset)
    if spec.external and any(row.get("base") != 0 for row in measured.values()):
        raise ValueError("独立排序层必须使用零分对照。")
    if (
        not isinstance(training, dict)
        or not all(
            isinstance(training.get(arm), dict)
            and [training[arm].get(k) for k in ("cases", "positives", "negatives")]
            == [train.counts[k] for k in ("pairs", "positive", "negative")]
            for arm in ("base", "start", "trained")
        )
        or training.get("steps") != head.STEPS
        or training.get("penalty") != head.PENALTY
    ):
        raise ValueError("训练记录与样本数或优化参数不匹配。")
    if "selection" in training:
        cv = training["selection"]
        scores = cv["scores"]
        expected = selection.choose(scores) if scores else 0.0
        if (
            training.get("comparisons") != len(head.comparisons(train))
            or training.get("ranking") != expected
            or cv["weight"] != expected
            or cv["folds"] != (selection.FOLDS if scores else 0)
            or scores
            and tuple(row["weight"] for row in scores) != selection.WEIGHTS
        ):
            raise ValueError("训练内分组交叉验证与选用的排序权重不一致。")
    previous_support = None
    if "parent_training" in training:
        source = training["parent_training"]
        if not parent or not source or any(k not in train.records for k in source):
            raise ValueError("找不到上轮适配器的训练来源。")
        previous_support = samples.coverage(train.records[k] for k in source)
    fresh = fresh_ids(check, previous_checks)
    assessment = _check_scope(train, check, fresh, measured, parent, previous_support)
    return {
        "kind": "rknn-bridge.quantization-learning",
        "schema_version": 1 if spec == models.DEFAULT else 2,
        **({} if spec == models.DEFAULT else {"model": spec.record()}),
        "base_sha256": spec.sha256,
        "engine_sha256": signature,
        "template_sha256": template_digest(spec),
        "adapter_sha256": adapter_sha,
        "parent": parent,
        "data": corpus.manifest(dataset),
        "fresh": fresh,
        "training": training,
        "scores": measured,
        "evaluation": assessment,
    }


def verify(dataset, report, previous_checks):
    for k in ("engine_sha256", "adapter_sha256"):
        if not isinstance(report.get(k), str) or not samples.SHA.fullmatch(report[k]):
            raise ValueError("训练凭证缺少有效的文件指纹。")
    _check_manifest(dataset, report["data"])
    snapshot = corpus.subset(dataset, report["data"])
    rebuilt = receipt(
        snapshot,
        spec=models.from_report(report),
        parent=report["parent"],
        measured=report["scores"],
        adapter_sha=report["adapter_sha256"],
        signature=report["engine_sha256"],
        training=report["training"],
        previous_checks=previous_checks,
    )
    if canonical_digest(rebuilt) != canonical_digest(report):
        raise ValueError("学习报告与逐条复测、数据划分或底座不一致。")
    return rebuilt["evaluation"]


def train_round(
    dataset,
    cache,
    output,
    engine,
    *,
    progress,
    cancel,
    previous=None,
    previous_checks=(),
    objective="auto",
    parent_training=None,
):
    training, check = corpus.split(dataset)
    corpus.sufficient(training, check)
    progress("verify", 0, 1)
    signature = engine.verify(cancel)
    spec = models.of(engine)
    prior = None
    parent = ""
    if previous:
        parent, prior_path, prior_hash = previous
        prior = head.decode(prior_path, prior_hash, spec)
    rows = list(training.examples.values())
    activations, z = features.training_inputs(cache, engine, signature, rows, progress, cancel)
    cv = (
        selection.cross_validate(training, activations, z, progress, cancel)
        if objective == "auto"
        else {"folds": 0, "scores": [], "weight": 0.0}
    )
    progress("fit", 0, 1)
    delta, history = head.fit(
        activations,
        z,
        [e.label for e in rows],
        previous=prior,
        cancel=cancel,
        contrasts=head.comparisons(training),
        ranking=cv["weight"],
    )
    history["selection"] = cv
    if parent_training:
        history["parent_training"] = parent_training
    artifact = Path(output) / spec.artifact
    raw = head.encode(delta, spec)
    digest = hashlib.sha256(raw).hexdigest()
    with artifact.open("xb") as stream:
        stream.write(raw)
    head.decode(artifact, digest, spec)
    arms = {"base": None}
    if previous:
        arms["previous"] = prior_path
    arms["candidate"] = artifact
    if engine.signature() != signature:
        raise ValueError("学习期间本机推理引擎已变化。")
    measured = evaluation.measure(engine, check, arms, progress, cancel)
    runtime.interrupted(cancel)
    if engine.verify(cancel) != signature:
        raise ValueError("复测期间本机推理引擎已变化。")
    if previous:
        head.decode(prior_path, prior_hash, spec)
    head.decode(artifact, digest, spec)
    return receipt(
        dataset,
        spec=spec,
        parent=parent,
        measured=measured,
        adapter_sha=digest,
        signature=signature,
        training=history,
        previous_checks=previous_checks,
    )
