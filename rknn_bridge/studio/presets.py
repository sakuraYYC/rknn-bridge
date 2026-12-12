"""Settings transport. Never carry samples, sample identifiers, credentials or prior acceptance."""

from ..json_input import canonical_digest, read_json
from ..profiles import get_profile
from .bundle import artifact_path
from .settings import DEFAULTS, checked

KIND = "rknn-bridge-preset"
FIELDS = frozenset(DEFAULTS) - {"labels", "fixed"}
TOP = {
    "schema_version",
    "kind",
    "action",
    "ports",
    "sdk",
    "options",
    "fixed_required",
    "classification",
    "sha256",
}


def _ports(info):
    return {
        k: [{key: port.get(key) for key in ("name", "shape", "dtype", "layout")} for port in info[k]]
        for k in ("inputs", "outputs")
    }


def create(task, result, project):
    cfg = read_json(artifact_path(task, result, "settings.json"))
    if (
        canonical_digest(cfg) != result["config_sha256"]
        or result["model_sha256"] != project["model_sha256"]
    ):
        raise ValueError("任务配置或源模型指纹不匹配。")
    preset = {
        "kind": KIND,
        "schema_version": 1,
        "action": result["action"],
        "ports": _ports(project["info"]),
        "sdk": {k: result["plan"][k] for k in ("family", "version")},
        "options": {k: cfg[k] for k in sorted(FIELDS)},
        "fixed_required": bool(cfg.get("fixed")),
        "classification": cfg["labels"]["output"] if cfg.get("labels") else None,
    }
    return {**preset, "sha256": canonical_digest(preset)}


def inspect(project, preset):
    if (
        not isinstance(preset, dict)
        or set(preset) != TOP
        or preset["kind"] != KIND
        or type(preset["schema_version"]) is not int
        or preset["schema_version"] != 1
        or type(preset["fixed_required"]) is not bool
        or not isinstance(preset["options"], dict)
        or set(preset["options"]) != FIELDS
        or canonical_digest({k: v for k, v in preset.items() if k != "sha256"}) != preset["sha256"]
    ):
        raise ValueError("模板格式或 SHA-256 不符。请使用任务详情下载的转换模板 JSON。")
    ports = _ports(project["info"])
    for key, label in (("inputs", "输入"), ("outputs", "输出")):
        if not isinstance(preset["ports"], dict) or preset["ports"].get(key) != ports[key]:
            raise ValueError(f"模型{label}与模板不一致。请核对名称、顺序、形状、布局及类型。")
    output = preset["classification"]
    if output is not None and output not in {p["name"] for p in ports["outputs"]}:
        raise ValueError("模板中的分类输出不属于当前模型。")
    raw = preset["options"]
    if not isinstance(raw["target"], str):
        raise ValueError("模板芯片名称不正确。")
    profile = get_profile(raw["target"])
    if preset["sdk"] != {"family": profile.family, "version": profile.version}:
        raise ValueError("模板所需的 SDK 版本与当前版本不同，请重新检查转换设置。")
    media = raw["media"]
    preparing = raw["mode"] != "none" or raw["validation"] or raw["holdout"]
    kind = {"image": "image", "pcm16": "audio"}.get(media["kind"]) if media is not None else "tensor"
    if not kind or media is not None and not preparing:
        raise ValueError("模板中的前处理合同无效。")
    if preparing and project["samples"] and project["samples"][0]["kind"] != kind:
        raise ValueError("项目样本与模板要求的媒体类型不一致。")
    cfg, _ = checked(project, preset["action"], raw, draft_kind=kind)
    if cfg["media"] != media:
        raise ValueError("模板中的前处理合同已过期或被修改。")
    if cfg["adapt"] and not project["info"].get("preflight"):
        raise ValueError("当前图没有与模板匹配的适配节点。")
    minimum = cfg["validation"] + cfg["holdout"] + max(int(cfg["mode"] != "none"), cfg["limit"])
    return {
        "action": preset["action"],
        "config": cfg,
        "classification": output,
        "fixed_required": preset["fixed_required"],
        "sha256": preset["sha256"],
        "sample_kind": kind if preparing else None,
        "minimum": minimum,
        "review_layers": bool(cfg["keep_layers"] or cfg["quantize_layers"] or cfg["groups"]),
    }
