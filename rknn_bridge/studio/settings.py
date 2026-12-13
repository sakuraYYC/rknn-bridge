"""Validate browser controls before allocating a worker or starting an SDK."""

import json
import math

from ..plan import normalization, resolve_inputs
from ..preprocessing import validate_media
from ..profiles import canonical_target, get_profile
from ..quantization import apply_quantization, available_modes
from ..search import MAX_BUDGET, MAX_GROUPS, STRATEGIES
from ..study import validate_limits
from ..voice_demo import RATE
from .files import MAX_SOURCES
from .manifests import validate_split, validate_values

ACTIONS = ("plan", "baseline", "layers", "convert", "evaluate", "tune")
DEFAULTS = {
    "target": "rk3588",
    "mode": "none",
    "shapes": {},
    "mean": None,
    "std": None,
    "algorithm": None,
    "granularity": None,
    "dtype": None,
    "keep_layers": [],
    "quantize_layers": [],
    "media": None,
    "validation": 0,
    "holdout": 0,
    "seed": 2026,
    "limit": 0,
    "labels": None,
    "rmse": {},
    "budget": 6,
    "strategy": "sensitivity",
    "groups": [],
    "max_fp16": None,
    "max_bytes": None,
    "adapt": False,
    "max_new_errors": 0,
    "fixed": None,
}


def shape_args(config):
    return [f"{name}={','.join(map(str, dims))}" for name, dims in config["shapes"].items()]


def numeric(value, name):
    if type(value) not in (int, float) or not 0 <= value <= 1e308:
        raise ValueError(f"{name} 须为非负有限数。")


def labels(spec, samples, outputs, fixed):
    if spec is None:
        return
    if (
        not isinstance(spec, dict)
        or set(spec) != {"output", "values"}
        or not isinstance(spec["output"], str)
        or spec["output"] not in outputs
        or not isinstance(spec["values"], dict)
    ):
        raise ValueError("请指定分类输出和对应的类别标注。")
    values = spec["values"]
    validate_values(values, samples, fixed)
    shape = outputs[spec["output"]]["shape"]
    count = None
    if shape and all(type(d) is int for d in shape):
        if sum(d != 1 for d in shape) != 1 or (len(shape) > 1 and shape[0] != 1):
            raise ValueError("分类输出需要单样本类别向量，例如 [1,C]。")
        count = math.prod(shape)
    if any(
        type(label) is not int or label < 0 or (count and label >= count) for label in values.values()
    ):
        raise ValueError("类别须为从 0 开始且不超出分类输出范围的整数。")


def checked(project, action, raw, *, draft_kind=None):
    """Validate a submission or a data-free preset. A preset is never an executable job."""
    if not isinstance(raw, dict) or set(raw).difference(DEFAULTS) or action not in ACTIONS:
        raise ValueError("操作或配置项未识别，请刷新工作台。")
    c = dict(DEFAULTS, **raw)
    # Reject malformed Unicode and non-finite values even in optional controls.
    json.dumps(c, ensure_ascii=False, allow_nan=False).encode()
    if not isinstance(c["target"], str) or not isinstance(c["mode"], str):
        raise ValueError("请选择目标芯片和精度方案。")
    chip = c["target"] = canonical_target(c["target"])
    profile = get_profile(chip)
    if c["mode"] not in available_modes(chip):
        raise ValueError("此芯片不支持所选精度方案。")
    if action in ("evaluate", "tune") and profile.family != "toolkit2":
        raise ValueError("Toolkit1 不支持 PC 模拟器，请选择直接编译并在设备上验收。")
    if action == "layers" and c["mode"] != "hybrid":
        raise ValueError("请先选择手动混合精度。")
    if action == "tune" and (c["mode"] != "ptq" or "hybrid" not in available_modes(chip)):
        raise ValueError("分支搜索须以支持混合精度的 Toolkit2 PTQ 配方为起点。")
    if action != "tune" and (
        c["adapt"] or c["groups"] or c["max_fp16"] is not None or c["max_bytes"] is not None
    ):
        raise ValueError("图适配、候选分组与资源上限仅用于搜索任务。")
    if action not in ("tune", "evaluate") and c["rmse"]:
        raise ValueError("RMSE 门限需要选择编译评估或分支搜索。")
    shapes = c["shapes"]
    if not isinstance(shapes, dict) or any(
        not isinstance(k, str)
        or not isinstance(v, list)
        or not v
        or any(type(n) is not int or n <= 0 or n > 2**31 - 1 for n in v)
        for k, v in shapes.items()
    ):
        raise ValueError("输入尺寸必须为正整数数组。")
    ports = resolve_inputs(project["info"]["inputs"], profile, shape_args(c))
    for key in ("validation", "holdout", "limit", "seed", "budget", "max_new_errors"):
        upper = 2**32 - 1 if key == "seed" else MAX_SOURCES
        if type(c[key]) is not int or not 0 <= c[key] <= upper:
            raise ValueError(f"{key} 必须是 0 至 {upper} 的整数。")
    rows = project["samples"]
    if c["fixed"] is not None:
        split = c["fixed"]
        validate_split(split, rows)
        if c["mode"] != "none" and not split["calibration"]:
            raise ValueError("固定清单中缺少量化校准样本。")
        counts = {
            "validation": len(split["validation"]),
            "holdout": len(split["holdout"]),
            "limit": len(split["calibration"]) if c["mode"] != "none" else 0,
        }
        if any(key in raw and raw[key] != n for key, n in counts.items()):
            raise ValueError("请求的数量与固定清单不一致，请重新载入清单或切换到自动划分。")
        c.update(counts)
    required = c["validation"] + c["holdout"] + (c["mode"] != "none")
    if draft_kind is None and len(rows) < required:
        raise ValueError(
            f"当前有 {len(rows)} 个样本，至少还需 {required - len(rows)} 个不同样本。"
            "量化需要独立的校准数据。"
        )
    if action == "evaluate" and not c["validation"]:
        raise ValueError("编译并评估需要至少 1 个验证样本。")
    if action == "baseline" and (not c["validation"] or len(ports) != 1):
        raise ValueError("CPU 浮点试跑需要单输入模型。请在样本页至少分出 1 个验证样本。")
    if action == "tune" and (not c["validation"] or not c["holdout"]):
        raise ValueError("搜索需要校准、验证、留出三组独立数据。")
    if draft_kind is None and c["limit"] and c["limit"] + c["validation"] + c["holdout"] > len(rows):
        raise ValueError("指定的三组样本数超过可用数量。校准数量填 0 可使用剩余样本。")
    if c["mode"] != "none" and len(ports) != 1:
        raise ValueError("多输入校准请从命令行指定多列样本清单。")
    if c["mode"] == "none" and c["limit"]:
        raise ValueError("未启用量化，请将校准数量设为 0。")
    apply_quantization(
        {"target": chip, "calibration_rows": int(c["mode"] != "none")},
        c["mode"],
        c["algorithm"],
        c["granularity"],
        c["dtype"],
    )
    for key in ("mean", "std"):
        if c[key] is not None:
            normalization(json.dumps(c[key], allow_nan=False), ports, key == "std")
    if (rows or draft_kind is not None) and (c["mode"] != "none" or c["validation"] or c["holdout"]):
        kind = draft_kind or rows[0]["kind"]
        if kind == "audio":
            c["media"] = {
                "schema_version": 1,
                "kind": "pcm16",
                "sample_rate": RATE,
                "channels": 1,
                "samples": RATE,
            }
        if kind == "image" and (not isinstance(c["media"], dict) or c["media"].get("kind") != "image"):
            raise ValueError("请确认图像的布局、颜色顺序和缩放方式。")
        if kind == "tensor" and c["media"] is not None:
            raise ValueError("NPY 直接按输入张量读取，不应叠加媒体转换。")
        if c["media"] is not None:
            media = validate_media(c["media"], ports[0])
            if media.get("scale", 1) < 2**-126:
                raise ValueError("像素倍率过小，无法按 float32 正常表示。")
            if (media.get("scale", 1) != 1 or kind == "audio") and c["std"] is not None:
                raise ValueError("样本已缩放，请勿重复配置 SDK 标准差。")
    else:
        c["media"] = None
    for key in ("keep_layers", "quantize_layers", "groups"):
        names = c[key]
        if (
            not isinstance(names, list)
            or len(names) > (MAX_GROUPS if key == "groups" else 4096)
            or not all(isinstance(n, str) and n.strip() and len(n) <= 1024 for n in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError("层名或分组需要不重复的非空名称，支持结尾带 * 的前缀。")
    selected = bool(c["keep_layers"]) + bool(c["quantize_layers"])
    if selected > 1 or (selected and c["mode"] != "hybrid"):
        raise ValueError("仅手动混合精度可以选择层，请选择一种保留方式。")
    if not selected and c["mode"] == "hybrid" and action != "layers":
        raise ValueError("请先读取 SDK 层清单，再选择至少一个层或分支前缀。")
    outputs = {port["name"]: port for port in project["info"]["outputs"]}
    if not isinstance(c["rmse"], dict) or not c["rmse"].keys() <= outputs.keys():
        raise ValueError("请为已有的输出设置 RMSE 上限。")
    for name, value in c["rmse"].items():
        numeric(value, name)
    if (
        type(c["adapt"]) is not bool
        or c["strategy"] not in (*STRATEGIES, "sensitivity_only")
        or not 3 <= c["budget"] <= MAX_BUDGET
    ):
        raise ValueError(f"请检查图适配、搜索策略和预算，编译预算可选 3 到 {MAX_BUDGET}。")
    if action == "tune" and not c["rmse"]:
        raise ValueError("分支搜索需要给至少一个输出设置 RMSE 上限。")
    if action == "tune" or c["rmse"]:
        validate_limits(
            {"rmse": c["rmse"], "bytes": c["max_bytes"], "fp16_groups": c["max_fp16"]}, outputs
        )
    labels(c["labels"], rows, outputs, c["fixed"])
    return c, ports
