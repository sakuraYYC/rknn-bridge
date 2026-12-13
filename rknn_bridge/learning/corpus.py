"""Append-only, content-addressed training and evaluation sets."""

from dataclasses import dataclass

from ..json_input import canonical_digest
from .samples import pairs, scope, validate

MAX_RECORDS = 512
MAX_EXAMPLES = 2048
PARTS = ("train", "check")
REQUIREMENTS = {"components": 4, "pairs": 24, "positive": 5, "negative": 5}


def empty():
    return {part: {} for part in PARTS}


@dataclass
class Partition:
    records: dict
    examples: dict
    by_graph: dict
    components: int

    @property
    def counts(self):
        positive = sum(e.label for e in self.examples.values())
        return {
            "graphs": len({d["model"] for d in self.records.values()}),
            "records": len(self.records),
            "components": self.components,
            "pairs": len(self.examples),
            "positive": positive,
            "negative": len(self.examples) - positive,
        }


def components(records):
    """Connected components for disjoint folds, including all transitive dataset links."""
    connected = []
    for key in sorted(records):
        identifiers = scope(records[key])
        keys = {key}
        independent = []
        for other, members in connected:
            if other & identifiers:
                identifiers.update(other)
                keys.update(members)
            else:
                independent.append((other, members))
        connected = [*independent, (identifiers, keys)]
    return [members for _, members in connected]


def _partition(records):
    if not isinstance(records, dict) or len(records) > MAX_RECORDS:
        raise ValueError("每个学习分区最多容纳 512 份实验。")
    examples, by_graph = {}, {}
    fingerprints = 0
    for key in sorted(records):
        data = validate(records[key])
        fingerprints += len(data.get("inputs", []))
        if fingerprints > 200000:
            raise ValueError("单个学习分区最多容纳 20 万条逐行指纹，请另建学习库。")
        if key != canonical_digest(data):
            raise ValueError("学习数据与原始指纹不符。")
        entries = {}
        for e in pairs(data):
            if e.label is None:
                continue
            sample_id = canonical_digest(
                [data["model"], data["calibration"], data["validation"], e.pair, e.key]
            )
            old = examples.get(sample_id)
            if old and old != e:
                raise ValueError("同一实验的分支组合出现冲突标签，请核对原始测量。")
            examples[sample_id] = e
            entries[e.pair] = sample_id
        if not entries:
            raise ValueError("找不到实测完整的 PTQ、两条单组与对应双组结果。")
        by_graph[key] = entries
    if len(examples) > MAX_EXAMPLES:
        raise ValueError(f"单个分区最多使用 {MAX_EXAMPLES} 个实测组合，请另建学习库。")
    return Partition(records, examples, by_graph, len(components(records)))


def split(dataset):
    if not isinstance(dataset, dict) or set(dataset) != set(PARTS):
        raise ValueError("需要训练和独立复测两个分区。")
    training, check = (_partition(dataset[p]) for p in PARTS)
    identities = [{v for d in p.records.values() for v in scope(d)} for p in (training, check)]
    if identities[0] & identities[1]:
        raise ValueError("两个分区共享模型、校准集、验证集或同一个输入张量，禁止跨区训练。")
    if {e.key for e in training.examples.values()} & {e.key for e in check.examples.values()}:
        raise ValueError("训练和独立复测出现完全相同的提示，不能继续。")
    return training, check


def extend(dataset, additions):
    """Validate the entire transaction before persisting even one observation."""
    updated = {p: dict(dataset[p]) for p in PARTS}
    for part, data in additions:
        if part not in PARTS:
            raise ValueError("请选择 train 或 check 分区。")
        validate(data)
        updated[part][canonical_digest(data)] = data
    split(updated)
    return updated


def subset(dataset, manifest):
    return {p: {h: dataset[p][h] for h in manifest[p]} for p in PARTS}


def manifest(dataset):
    return {p: sorted(dataset[p]) for p in PARTS}


def sufficient(train, check):
    for partition, name in ((train, "训练"), (check, "复测")):
        c = partition.counts
        if any(c[name] < target for name, target in REQUIREMENTS.items()):
            raise ValueError(
                f"{name}区需要至少 4 组互不共享模型和数据的实验，24 个实测组合，正负例各至少 5 个。"
            )
