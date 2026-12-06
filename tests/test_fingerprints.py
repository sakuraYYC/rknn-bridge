import hashlib
from unittest.mock import patch

from rknn_bridge.fingerprints import DatasetFingerprints, dataset_signature, file_digest


def test_identical_bytes_at_other_paths_and_ordered_whole_rows(tmp_path):
    a, b, copy = [tmp_path / n for n in ("camera-A.png", "depth.npy", "持出 验证.png")]
    a.write_bytes(b"first")
    b.write_bytes(b"second")
    copy.write_bytes(a.read_bytes())
    cache = DatasetFingerprints()
    train = cache.rows([[a, b], [b, a], [a, b]])
    held_out = cache.rows([[copy, b], [b, copy], [copy, copy]])
    assert train[0] == train[2] == held_out[0]
    assert train[1] == held_out[1] != train[0]
    assert sum(row in set(train) for row in held_out) == 2
    assert dataset_signature(train) != dataset_signature(train[:2])
    assert dataset_signature(train[:2]) != dataset_signature(reversed(train[:2]))
    assert dataset_signature(cache.rows([[a], [b]])) != dataset_signature(cache.rows([[a, b]]))


def test_file_is_streamed_once_across_manifests(tmp_path):
    sample = tmp_path / "frame"
    # Cross a block boundary.
    payload = b"a" * (1024 * 1024) + b"b"
    sample.write_bytes(payload)
    assert file_digest(sample) == hashlib.sha256(payload).hexdigest()
    with patch("rknn_bridge.fingerprints.file_digest", wraps=file_digest) as read:
        cache = DatasetFingerprints()
        train = cache.rows([[sample, sample], [sample]])
        same = cache.rows([[sample.resolve(), sample], [sample]])
        assert train == same
        read.assert_called_once_with(sample.resolve())
