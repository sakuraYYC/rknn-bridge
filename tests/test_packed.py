"""The large-output replay codec must fail closed before applying accuracy gates."""

import base64
import hashlib

import numpy as np
import pytest

from rknn_bridge import board


def packed(values):
    raw = values.astype("<f4", copy=False).tobytes()
    return dict(
        argmax=int(values.argmax()),
        elements=values.size,
        f32le_base64=base64.b64encode(raw).decode("ascii"),
        f32le_sha256=hashlib.sha256(raw).hexdigest(),
    )


def test_legacy_scores_boundary():
    row = dict(values=list(range(1024)), elements=1024, argmax=1023)
    scores, available = board._scores(row, (1, 1, 32, 32), 0)
    assert available == 0 and scores[0, 0, 31, 31] == 1023 and scores.dtype == np.float32
    for edit in (
        {"argmax": True},
        {"values": [False] * 1024},
        {"f32le_sha256": ""},
        {"elements": 1024.0},
    ):
        with pytest.raises(ValueError):
            board._scores({**row, **edit}, scores.shape, 0)


@pytest.mark.parametrize("shape", [(1, 1025), (1, 1, 38, 27), (1, 2, 25, 21), (1, 1, 512, 512)])
def test_round_trip_and_cumulative_limit(shape):
    values = np.linspace(-0.5, 1.5, np.prod(shape), dtype=np.float32).reshape(shape)
    row = packed(values)
    scores, remaining = board._scores(row, shape, 2 * values.nbytes - 1)
    assert remaining == values.nbytes - 1
    np.testing.assert_array_equal(scores, values)
    with pytest.raises(ValueError, match="32 MiB"):
        board._scores(row, shape, remaining)
    assert board._scores(row, shape, values.nbytes)[1] == 0


def test_no_forged_argmax_ambiguous_sources_or_bad_bytes():
    x = np.arange(1025, dtype=np.float32)
    row = packed(x)
    encoded = row["f32le_base64"]
    for edit in (
        {"argmax": 0},
        {"argmax": True},
        {"elements": 1026},
        {"f32le_sha256": "f" * 64},
        {"f32le_base64": encoded[:-1]},
        {"f32le_base64": "!" + encoded[1:]},
        {"f32le_base64": "B" + encoded[1:]},
        {"values": x.tolist()},
        packed(np.full_like(x, np.inf)),
    ):
        with pytest.raises(ValueError):
            board._scores({**row, **edit}, x.shape, board.MAX_PACKED_OUTPUT)
    for key in row:
        with pytest.raises(ValueError):
            board._scores({k: v for k, v in row.items() if k != key}, x.shape, board.MAX_PACKED_OUTPUT)
