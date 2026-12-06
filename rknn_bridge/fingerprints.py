"""Content fingerprints for ordered datasets. Filenames are excluded."""

import hashlib
from pathlib import Path


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class DatasetFingerprints:
    """Share the file hash cache across manifests in a single assessment."""

    def __init__(self):
        self._files = {}

    def rows(self, groups):
        hashes = []
        for group in groups:
            row = hashlib.sha256()
            for item in group:
                path = Path(item).resolve()
                if path not in self._files:
                    self._files[path] = bytes.fromhex(file_digest(path))
                # Each input contributes exactly 32 bytes in model input order.
                row.update(self._files[path])
            hashes.append(row.hexdigest())
        return tuple(hashes)


def dataset_signature(row_hashes):
    digest = hashlib.sha256()
    for row_hash in row_hashes:
        digest.update(bytes.fromhex(row_hash))
    return digest.hexdigest()
