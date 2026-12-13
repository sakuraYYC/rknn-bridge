"""Bounded cache of frozen, training-only activations. No language, paths, images or pickle."""

import hashlib
import math
import struct
import tempfile
from pathlib import Path

import numpy as np

from ..json_input import canonical_digest
from ..studio.files import local
from .runtime import WIDTH, interrupted

_LENGTH = 32 + 8 + WIDTH * 4
# Includes the pooling and the two-token sampling protocol. Prompt digests are part of the key.
FEATURE_VERSION = "qwen3-last-AB-v1"


def _load(path, key):
    if not path.is_file() or path.stat().st_size != _LENGTH:
        return None
    data = path.read_bytes()
    if hashlib.sha256(key.encode() + data[32:]).digest() != data[:32]:
        return None
    score = struct.unpack_from("<d", data, 32)[0]
    activation = np.frombuffer(data[40:], dtype="<f4")
    if not math.isfinite(score) or not 2 < np.linalg.norm(activation) < 1e5:
        return None
    return score, activation


def _write(path, key, score, activation):
    data = struct.pack("<d", score) + np.asarray(activation, dtype="<f4").tobytes()
    digest = hashlib.sha256(key.encode() + data).digest()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(digest + data)
    temp = Path(stream.name)
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def training_inputs(cache, runtime, signature, examples, progress, cancel):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    n = len(examples)
    activations = np.empty((n, WIDTH), dtype=np.float32)
    scores = np.empty(n, dtype=np.float64)
    missing = []
    for i, e in enumerate(examples):
        interrupted(cancel)
        key = canonical_digest([FEATURE_VERSION, signature, e.key])
        path = local(cache, key + ".bin", exists=False)
        row = _load(path, key)
        if row is None:
            missing.append((i, key, path))
        else:
            scores[i], activations[i] = row
    progress("features", n - len(missing), n)
    if missing:
        with runtime.open(embeddings=True, cancel=cancel) as engine:
            for start in range(0, len(missing), 4):
                indices = [i for i, _, _ in missing[start : start + 4]]
                activations[indices] = engine.features([examples[i].prompt for i in indices])
                progress("features", n - len(missing) + start + len(indices), n)
        progress("teacher", n - len(missing), n)
        with runtime.open(cancel=cancel) as engine:
            for j, (i, key, path) in enumerate(missing):
                scores[i] = engine.logit(examples[i].prompt)
                _write(path, key, scores[i], activations[i])
                progress("teacher", n - len(missing) + j + 1, n)
    return activations, scores
