"""Causal training inputs: PTQ and two single-group trials only. Never read retest measurements."""

import math
import re
from dataclasses import dataclass
from itertools import combinations

from ..json_input import canonical_digest
from ..study import validate_study

VERSION = 1
TARGET = "rk3588"
SDK_VERSION = "2.5.0"
MAX_GROUPS = 8
MAX_OUTPUTS = 16
ROLES = {
    "int": r"(?:_|/)(?:u?int8|quantize|dequantize)$",
    "mm": r"(?:_|/)(?:mm|matmul|gemm)$",
    "pool": r"(?:_|/)(?:mean|pool|avgpool|globalaveragepool)$",
    "shape": r"(?:_|/)(?:tp|rs|reshape|flatten|transpose)$",
    "add": r"(?:_|/)(?:add|sum|sum-rs)$",
    "conv": r"(?:_|/)(?:conv|conv2d)$",
    "act": r"(?:_|/)(?:act|relu|act-rs|relu-rs)$",
}
SHA = re.compile("[0-9a-f]{64}")
GAIN = 0.20
SYSTEM = """根据 RKNN 的两组单独测试，预测同时保留 FP16 能否产生额外收益。
A = 有强协同，组合的最差相对 RMSE 比 PTQ 和两个单组中最优的再降至少 20%。
B = 改善不足 20% 或误差变大。大部分组合属于 B，计算层与相邻精度转换层可能例外。
只输出 A 或 B。"""


def _role(layer):
    return next((k for k, rx in ROLES.items() if re.search(rx, layer, re.IGNORECASE)), "other")


def _kind(group):
    # No raw node names, paths or text from uploaded files enter the prompt.
    roles = sorted({_role(layer) for layer in group["layers"]})
    return {"count": len(group["layers"]), "ops": roles}


def _row(t, names):
    return {"groups": t["groups"], "bytes": t["bytes"], "rmse": [t["rmse"][n] for n in names]}


def _supported(study):
    if (study["target"], study["sdk_version"]) != (TARGET, SDK_VERSION):
        raise ValueError("此版学习任务仅支持 RK3588 与 Toolkit2 2.5.0，不能混用编译环境。")
    if not 2 <= len(study["groups"]) <= MAX_GROUPS:
        raise ValueError("学习分支协同需要 2 至 8 个候选组。")


def observation(raw):
    """Extract path-free validation evidence. validate_study also recomputes the original verdict."""
    study = validate_study(raw)
    _supported(study)
    names = sorted(study["trials"][0]["rmse"])
    splits = study["splits"]
    data = {
        "schema_version": VERSION,
        "target": TARGET,
        "sdk_version": SDK_VERSION,
        "model": study["model_sha256"],
        "calibration": splits["calibration"]["sha256"],
        "validation": splits["validation"]["sha256"],
        "limits": {
            "rmse": [study["limits"]["rmse"].get(name) for name in names],
            "bytes": study["limits"].get("bytes"),
            "fp16_groups": study["limits"].get("fp16_groups"),
        },
        "groups": [_kind(g) for g in study["groups"]],
        "trials": sorted(
            (_row(t, names) for t in study["trials"] if "error" not in t and len(t["groups"]) <= 2),
            key=lambda t: (len(t["groups"]), t["groups"]),
        ),
    }
    if "learning_inputs" in study:
        data["inputs"] = study["learning_inputs"]
    return validate(data)


def validate(data):
    """Accept only the small numeric schema. Private raw studies never enter the replay store."""
    fields = {
        "schema_version",
        "target",
        "sdk_version",
        "model",
        "calibration",
        "validation",
        "groups",
        "trials",
        "limits",
    }
    if (
        not isinstance(data, dict)
        or set(data) not in (fields, fields | {"inputs"})
        or type(data["schema_version"]) is not int
        or data["schema_version"] != VERSION
        or not isinstance(data["groups"], list)
        or not isinstance(data["trials"], list)
        or not data["trials"]
    ):
        raise ValueError("量化学习记录的结构或版本无效。")
    _supported(data)
    if "inputs" in data:
        rows = data["inputs"]
        if (
            not isinstance(rows, list)
            or not 2 <= len(rows) <= 8192
            or not all(isinstance(x, str) and SHA.fullmatch(x) for x in rows)
            or rows != sorted(set(rows))
        ):
            raise ValueError("学习记录含无效的逐行输入指纹。")
    for name in ("model", "calibration", "validation"):
        if not isinstance(data[name], str) or not SHA.fullmatch(data[name]):
            raise ValueError("学习记录指纹不完整。")
    if data["calibration"] == data["validation"]:
        raise ValueError("校准与验证指纹相同。")
    for group in data["groups"]:
        if (
            not isinstance(group, dict)
            or set(group) != {"count", "ops"}
            or type(group["count"]) is not int
            or not 1 <= group["count"] <= 1000000
            or not isinstance(group["ops"], list)
            or not 1 <= len(group["ops"]) <= group["count"]
            or any(not isinstance(o, str) or o not in (*ROLES, "other") for o in group["ops"])
            or group["ops"] != sorted(set(group["ops"]))
        ):
            raise ValueError("学习记录的算子摘要无效。")
    seen = set()
    for i, t in enumerate(data["trials"]):
        if (
            not isinstance(t, dict)
            or set(t) != {"groups", "rmse", "bytes"}
            or type(t["bytes"]) is not int
            or not 1 <= t["bytes"] < 2**53
            or not isinstance(t["groups"], list)
            or len(t["groups"]) > 2
            or bool(t["groups"]) != bool(i)
            or not isinstance(t["rmse"], list)
            or not 1 <= len(t["rmse"]) <= MAX_OUTPUTS
            or len(t["rmse"]) != len(data["trials"][0]["rmse"])
            or any(type(x) not in (int, float) or not 0 <= x <= 1e80 for x in t["rmse"])
            or any(type(g) is not int or not 0 <= g < len(data["groups"]) for g in t["groups"])
            or sorted(set(t["groups"])) != t["groups"]
            or tuple(t["groups"]) in seen
        ):
            raise ValueError("学习记录含重复组合或无效验证指标。")
        seen.add(tuple(t["groups"]))
    if min(data["trials"][0]["rmse"]) < 1e-30:
        raise ValueError("PTQ 含零或过小的误差分母，跳过相对误差训练。")
    limits = data["limits"]
    if (
        not isinstance(limits, dict)
        or set(limits) != {"rmse", "bytes", "fp16_groups"}
        or not isinstance(limits["rmse"], list)
        or len(limits["rmse"]) != len(data["trials"][0]["rmse"])
        or all(v is None for v in limits["rmse"])
        or any(
            v is not None and (type(v) not in (int, float) or not 0 <= v <= 1e80) for v in limits["rmse"]
        )
        or limits["bytes"] is not None
        and (type(limits["bytes"]) is not int or not 1 <= limits["bytes"] < 2**53)
        or limits["fp16_groups"] is not None
        and (type(limits["fp16_groups"]) is not int or not 2 <= limits["fp16_groups"] <= 512)
    ):
        raise ValueError("不适用双组学习的验证约束。")
    return data


def control(data):
    """Replay the existing sensitivity policy on the same prefix, with the original hard limits."""
    from ..search import next_groups

    source = sorted(
        (t for t in data["trials"] if len(t["groups"]) < 2), key=lambda t: (len(t["groups"]), t["groups"])
    )
    n = len(data["groups"])
    if len(source) != n + 1:
        return None
    limits = dict(data["limits"])
    limits["rmse"] = {str(i): x for i, x in enumerate(limits["rmse"]) if x is not None}
    prefix = [
        dict(t, id=f"T{i:02d}", rmse={str(j): x for j, x in enumerate(t["rmse"])})
        for i, t in enumerate(source)
    ]
    return tuple(next_groups(n, prefix, limits) or ())


def scope(data):
    """Keep each graph and both source sets in just one partition, even across roles."""
    return {data["model"], data["calibration"], data["validation"], *data.get("inputs", [])}


def pattern(groups, pair):
    """Unordered operator families and group sizes, without proprietary names."""
    return tuple(sorted((groups[i]["count"], tuple(groups[i]["ops"])) for i in pair))


def coverage(records):
    """Only actual positive or negative training measurements establish coverage."""
    return {pattern(data["groups"], e.pair) for data in records for e in pairs(data) if e.label is not None}


def predict_inputs(groups, trials):
    """Same prefix as the compiler sees. Ignore pairs, outcomes, errors and any holdout fields."""
    if not 2 <= len(groups) <= MAX_GROUPS:
        return []
    successful = [t for t in trials if "error" not in t and len(t["groups"]) < 2]
    if not successful or successful[0]["groups"]:
        return []
    names = sorted(successful[0]["rmse"])
    if len(names) > MAX_OUTPUTS or min(successful[0]["rmse"].values()) < 1e-30:
        return []
    return list(
        pairs({"groups": [_kind(g) for g in groups], "trials": [_row(t, names) for t in successful]})
    )


@dataclass(frozen=True)
class Example:
    pair: tuple
    prompt: str
    label: int | None
    gain: float | None

    @property
    def key(self):
        return canonical_digest(self.prompt)


def _error(base, row):
    return max(a / b for a, b in zip(row["rmse"], base["rmse"], strict=True))


def _summary(base, row, group):
    eff = _error(base, row) - 1
    magnitude = sum(abs(eff) >= bound for bound in (0.0005, 0.01, 0.05, 0.2))
    band = ("不变", "微小", "轻度", "明显", "很大")[magnitude]
    change = "无变化" if not magnitude else ("降低" if eff < 0 else "升高") + band
    size = row["bytes"] / base["bytes"] - 1
    return f"{' + '.join(group['ops'])}，{group['count']} 层，误差{change} ({eff:+.2%})，体积{size:+.1%}"


def _prompt(n, base, summaries):
    # Match Qwen3 chat without thinking. The only permitted continuations are tokens A and B.
    intro = f"RK3588，{n} 个分组，{len(base['rmse'])} 个输出。PTQ 最大 RMSE {max(base['rmse']):.5g}。"
    return (
        f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{intro}\n"
        + "\n".join(sorted(summaries))
        + "\n能否比最佳单组进一步明显改善？<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def pairs(data):
    """Scored only when the three parents and the joint trial have actual successful measurements."""
    groups = data["groups"]
    measured = {tuple(t["groups"]): t for t in data["trials"]}
    base = measured[()]
    singles = {i: measured[(i,)] for i in range(len(groups)) if (i,) in measured}
    for pair in combinations(singles, 2):
        best = min(1.0, *(_error(base, singles[i]) for i in pair))
        if best <= 0:
            continue
        prompt = _prompt(len(groups), base, (_summary(base, singles[i], groups[i]) for i in pair))
        label = gain = None
        if pair in measured:
            joint = _error(base, measured[pair])
            gain = 1.0 - joint / best
            if not math.isfinite(gain):
                continue
            label = int(joint <= (1 - GAIN) * best)
        yield Example(pair, prompt, label, gain)
