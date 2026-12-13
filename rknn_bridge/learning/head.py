"""Train a binary ranker, stored as native GGUF LoRA or a separate bounded projection."""

import hashlib
import math
import struct

import numpy as np

from ..json_input import canonical_digest
from .models import DEFAULT, MAX_WIDTH
from .runtime import interrupted

# The binary softmax depends only on the logit difference. Train that one free
# vector, split it symmetrically across A and B. Pad to eight lanes for CUDA.
LANES = 8
STEPS = 240
PENALTY = 0.0025


def comparisons(training):
    """Only compare two measured combinations of the same graph and same validation set."""
    indices = {key: i for i, key in enumerate(training.examples)}
    edges = set()
    for entries in training.by_graph.values():
        yes = [indices[k] for k in entries.values() if training.examples[k].label]
        no = [indices[k] for k in entries.values() if not training.examples[k].label]
        edges.update((i, j) for i in yes for j in no)
    return sorted(edges)


def probability(z):
    return np.exp(-np.logaddexp(0.0, -np.asarray(z, dtype=np.float64)))


def statistics(labels, scores):
    y = np.asarray(labels)
    z = np.asarray(scores, dtype=np.float64)
    if (
        y.ndim != 1
        or z.shape != y.shape
        or not len(y)
        or not np.all(np.isin(y, [0, 1]))
        or not np.isfinite(z).all()
    ):
        raise ValueError("无效的二分类测量。")
    pos = y == 1
    pred = z >= 0
    tp = int(np.sum(pos & pred))
    tn = int(np.sum(~pos & ~pred))
    p = int(pos.sum())
    n = len(y) - p
    return {
        "cases": len(y),
        "positives": p,
        "negatives": n,
        "tp": tp,
        "tn": tn,
        "fp": n - tn,
        "fn": p - tp,
        "accuracy": (tp + tn) / len(y),
        "balanced_accuracy": (tp / p + tn / n) / 2 if p and n else None,
        # Keep receipts portable across BLAS, NumPy and platform math libraries.
        "log_loss": round(float(np.mean(np.logaddexp(0.0, np.where(pos, -z, z)))), 10),
        "brier": round(float(np.mean((probability(z) - y) ** 2)), 10),
    }


def fit(
    features,
    base,
    labels,
    *,
    previous=None,
    penalty=PENALTY,
    steps=STEPS,
    cancel=None,
    contrasts=(),
    ranking=0.0,
):
    """Minimize regularized binary cross entropy in the span of frozen last-token activations.

    Use a separate scale along the mean direction, so the update can undo base
    token preference without a bias tensor. The update has one coefficient per
    input dimension. Rehearsal uses old and new examples with a prior on the
    previous accepted update. No validation scores enter this optimizer.
    """
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    z = np.asarray(base, dtype=np.float64)
    metrics = statistics(y, z)
    if (
        x.ndim != 2
        or x.shape[0] != len(y)
        or not 16 <= x.shape[1] <= MAX_WIDTH
        or not np.isfinite(x).all()
        or not metrics["positives"]
        or not metrics["negatives"]
        or not math.isfinite(penalty)
        or penalty <= 0
        or not 1 <= steps <= 2000
    ):
        raise ValueError("训练需要完整激活与正、负两类真实量化结果。")
    width = x.shape[1]
    prior = np.zeros(width) if previous is None else np.asarray(previous, dtype=np.float64)
    if prior.shape != (width,) or not np.isfinite(prior).all():
        raise ValueError("上轮更新维度不匹配。")
    mean = x.mean(axis=0)
    norm = float(np.linalg.norm(mean))
    if norm < 1e-6:
        raise ValueError("底座输出缺少有效均值。")
    axis = mean / norm
    along = x @ axis
    orth = x - np.outer(along, axis)
    scale = float(np.sqrt(np.mean(np.sum(orth**2, axis=1))))
    if scale < 1e-6:
        raise ValueError("样本激活没有可学习的差异。")
    design = np.column_stack((orth / scale, along / norm))
    gram = design @ design.T / len(y)
    weight = np.where(y == 1, metrics["negatives"] / metrics["positives"], 1.0)
    weight /= weight.mean()
    if not 0 <= ranking < 1 or len(contrasts) > 16 * len(y):
        raise ValueError("排序损失权重或对照组大小无效。")
    # Pairwise logistic loss on the differences between positive and negative
    # logits. Normalize the edge weights to sum to n, like the class weights.
    strength = ranking if len(contrasts) else 0.0
    weight *= 1 - strength
    curvature = weight.copy()
    if strength:
        edges = np.asarray(contrasts)
        if (
            edges.shape != (len(contrasts), 2)
            or edges.dtype.kind not in "iu"
            or edges.min() < 0
            or edges.max() >= len(y)
            or not (np.all(y[edges[:, 0]] == 1) and np.all(y[edges[:, 1]] == 0))
        ):
            raise ValueError("排序对照必须来自有收益与无收益的实测组合。")
        left, right = edges.T
        portion = strength * len(y) / len(edges)
        curvature += 2 * portion * np.bincount(edges.ravel(), minlength=len(y))
    # Bound the spectral norm by the maximum absolute row sum. Each logistic
    # edge contributes at most 1/4 on the diagonal and 1/4 off the diagonal.
    lipschitz = float(np.max(np.sum(np.abs(gram), axis=1)) * curvature.max() / 4 + penalty)
    momentum = (math.sqrt(lipschitz) - math.sqrt(penalty)) / (math.sqrt(lipschitz) + math.sqrt(penalty))
    current = np.zeros(len(y))
    point = current.copy()
    anchor = 0.25 * prior
    offset = z + x @ anchor
    for _ in range(steps):
        interrupted(cancel)
        logits = offset + gram @ point
        gradient = weight * (probability(logits) - y) + penalty * point
        if strength:
            residual = portion * probability(logits[right] - logits[left])
            gradient -= np.bincount(left, weights=residual, minlength=len(y))
            gradient += np.bincount(right, weights=residual, minlength=len(y))
        nxt = point - gradient / lipschitz
        point = nxt + momentum * (nxt - current)
        current = nxt
    update = design.T @ current / len(y)
    direction = update[:-1] / scale
    delta = anchor + direction + axis * (update[-1] / norm - direction @ axis)
    if not np.isfinite(delta).all() or np.max(np.abs(delta)) > 100:
        raise ValueError("权重更新异常，停止训练。")
    # Score the exact half precision weights that the runtime will load.
    delta = delta.astype("<f2").astype(np.float64)
    return delta, {
        "base": metrics,
        "start": statistics(y, z + x @ prior),
        "trained": statistics(y, z + x @ delta),
        "steps": steps,
        "penalty": penalty,
        "norm": float(np.linalg.norm(delta)),
        "ranking": strength,
        "comparisons": len(contrasts),
    }


def _string(s):
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _header(spec=DEFAULT):
    if spec.external:
        return (
            b"RKBRANK\x01" + bytes.fromhex(canonical_digest(spec.record())) + struct.pack("<I", spec.width)
        )
    # Narrow GGUF v3 writer. Two fixed, aligned FP16 matrices only. No model
    # parser, executable code, weight downloads or untrusted metadata.
    meta = {
        "general.architecture": spec.architecture,
        "general.type": "adapter",
        "general.name": "RKNN Bridge pair gain",
        "adapter.type": "lora",
    }
    if spec != DEFAULT:
        meta["rknn_bridge.base_sha256"] = spec.sha256
        meta["rknn_bridge.model"] = canonical_digest(spec.record())
    data = struct.pack("<4sIQQ", b"GGUF", 3, 2, len(meta) + 1)
    for k, v in meta.items():
        data += _string(k) + struct.pack("<I", 8) + _string(v)
    data += _string("adapter.lora.alpha") + struct.pack("<If", 6, float(LANES))
    for tag, cols, rows, offset in (
        ("a", spec.width, LANES, 0),
        ("b", LANES, spec.vocab, 2 * spec.width * LANES),
    ):
        data += _string("output.weight.lora_" + tag) + struct.pack("<IQQIQ", 2, cols, rows, 1, offset)
    return data + b"\0" * ((-len(data)) % 32)


def encode(delta, spec=DEFAULT):
    if np.shape(delta) != (spec.width,) or not np.isfinite(delta).all() or np.max(np.abs(delta)) > 100:
        raise ValueError("无效的适配器更新。")
    if spec.external:
        return _header(spec) + np.asarray(delta, dtype="<f2").tobytes()
    a = np.zeros((LANES, spec.width), dtype="<f2")
    b = np.zeros((spec.vocab, LANES), dtype="<f2")
    a[0] = delta
    b[spec.yes, 0], b[spec.no, 0] = 0.5, -0.5
    return _header(spec) + a.tobytes() + b.tobytes()


def decode(path, digest, spec=DEFAULT):
    """A different adapter, including a mutation outside the two active rows, is never loaded."""
    header = _header(spec)
    size = len(header) + (2 * spec.width if spec.external else 2 * LANES * (spec.width + spec.vocab))
    if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
        raise ValueError("本地适配器不存在或大小不符。")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("适配器指纹不匹配。")
    delta = np.frombuffer(raw, dtype="<f2", count=spec.width, offset=len(header)).astype(np.float64)
    if encode(delta, spec) != raw:
        raise ValueError("适配器与底座或允许的双词元输出层更新不匹配。")
    return delta
