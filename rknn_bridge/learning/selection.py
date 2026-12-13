"""Pick a ranking weight using only graph-disjoint folds within the training bank."""

import numpy as np

from . import corpus, evaluation, head, runtime

WEIGHTS = (0.0, 0.25, 0.50, 0.75)
FOLDS = 5


def choose(metrics):
    """Favor useful first builds, with fixed guardrails on both classification metrics."""
    base = metrics[0]
    feasible = [
        row
        for row in metrics
        if row["balanced_accuracy"] >= base["balanced_accuracy"] - 0.02
        and row["log_loss"] <= base["log_loss"] + 0.03
    ]
    return min(feasible, key=lambda row: (-row["hits"], row["log_loss"], row["weight"]))["weight"]


def cross_validate(train, features, base, progress, cancel):
    # No previous adapter in cross-validation. Its training data could include
    # a withheld fold. It is used only for the final optimization.
    original = {"folds": 0, "scores": [], "weight": 0.0}
    pools = corpus.components(train.records)
    if len(pools) < 2 * FOLDS or len(head.comparisons(train)) < 10:
        return original
    scored = {w: {} for w in WEIGHTS}
    index = {k: i for i, k in enumerate(train.examples)}
    matrix = np.asarray(features, dtype=np.float64)
    for fold in range(FOLDS):
        runtime.interrupted(cancel)
        progress("folds", fold, FOLDS)
        excluded = set().union(*pools[fold::FOLDS])
        records = {
            part: {k: v for k, v in train.records.items() if (k in excluded) == (part == "check")}
            for part in corpus.PARTS
        }
        try:
            learn, held = corpus.split(records)
        except ValueError:
            # Identical prompts must not appear in two folds. Prefer the fixed
            # classification objective when there is no unbiased contrast.
            return original
        if not learn.counts["positive"] or not learn.counts["negative"]:
            return original
        inside = [index[k] for k in learn.examples]
        outside = [index[k] for k in held.examples]
        comparison = head.comparisons(learn)
        for weight in WEIGHTS:
            delta, _ = head.fit(
                matrix[inside],
                base[inside],
                [e.label for e in learn.examples.values()],
                contrasts=comparison,
                ranking=weight,
                cancel=cancel,
            )
            z = base[outside] + matrix[outside] @ delta
            scored[weight].update(
                {k: {"candidate": float(value)} for k, value in zip(held.examples, z, strict=True)}
            )
    progress("folds", FOLDS, FOLDS)
    scores = []
    for weight, predictions in scored.items():
        metrics = head.statistics(
            [e.label for e in train.examples.values()],
            [predictions[k]["candidate"] for k in train.examples],
        )
        replay = evaluation._policy(train, predictions, ["candidate"])
        if replay["models"] < FOLDS or replay["possible"] < 2:
            return original
        scores.append(
            {
                "weight": weight,
                "models": replay["models"],
                "hits": replay["hits"]["candidate"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "log_loss": metrics["log_loss"],
            }
        )
    return {"folds": FOLDS, "scores": scores, "weight": choose(scores)}
