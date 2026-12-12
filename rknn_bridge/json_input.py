"""Read a user-supplied JSON document without silently replacing duplicate keys."""

import hashlib
import json
from pathlib import Path

MAX_LIBRARY_RECORD = 16 * 1024 * 1024


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("JSON 含有重复键，请为每个字段保留一个值。")
        result[key] = value
    return result


def parse_json(content):
    try:
        return json.loads(content, object_pairs_hook=_unique)
    except RecursionError as exc:
        raise ValueError("JSON 嵌套层级过深。") from exc


def read_json(path):
    return parse_json(Path(path).read_text(encoding="utf-8-sig"))


def canonical_digest(value):
    """Identify the data used for an answer, independently of JSON file formatting."""
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()
