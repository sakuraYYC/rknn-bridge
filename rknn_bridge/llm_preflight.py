"""Metadata-only RKLLM checks. No Python code or Jinja from a model directory is executed."""

import re
import unicodedata
from pathlib import Path

from .json_input import read_json

USER = "<｜User｜>"
ASSISTANT = "<｜Assistant｜>"
BOS = "<｜begin▁of▁sentence｜>"
TEMPLATES = ("plain", "chatml", "deepseek-r1", "smollm2")
SMOL = "You are a helpful AI assistant named SmolLM, trained by Hugging Face"


def _metadata(hf, name):
    path = Path(hf) / name
    if not path.exists():
        return {}
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 8 * 1024 * 1024:
        raise ValueError(f"请检查模型目录中的 {name} 文件。")
    obj = read_json(path)
    if not isinstance(obj, dict):
        raise ValueError(f"{name} 须为 JSON 对象。")
    return obj


def recommended_template(hf):
    meta = _metadata(hf, "tokenizer_config.json")
    template = meta.get("chat_template", "")
    if isinstance(template, str):
        if USER in template and ASSISTANT in template:
            return "deepseek-r1"
        if "<|im_start|>" in template and "<|im_end|>" in template:
            return "smollm2" if "SmolLM" in template else "chatml"
    return "plain"


def source_paths(model, reference):
    source = Path(model).resolve(strict=True)
    if source.is_file() and source.suffix.lower() == ".gguf":
        if not reference or not Path(reference).is_dir():
            raise ValueError("GGUF 验收需用 --reference 传入对应未量化的 Hugging Face 目录。")
        return source, Path(reference).resolve(strict=True), True
    if not source.is_dir() or reference:
        raise ValueError("输入本地 Hugging Face 目录或带 --reference 的 GGUF 文件。")
    return source, source, False


def probe(hf, *, target, dtype, cores, context, rates, budget):
    from .llm_study import VERSION, validate_job

    if not rates or type(budget) is not int or budget < 1 or len(rates) > 256:
        raise ValueError("需要正数编译预算和 1 至 256 个互不重复的混合比例。")
    for rate in rates:
        validate_job(target, dtype, cores, rate, context)
    if len(set(rates)) != len(rates):
        raise ValueError("混合比例不能重复。")
    cfg = _metadata(hf, "config.json")
    family = cfg.get("model_type", "unknown")
    if not isinstance(family, str) or not re.fullmatch("[A-Za-z0-9_.-]{1,80}", family):
        raise ValueError("模型架构名称无效。")
    width = cfg.get("hidden_size")
    max_len = cfg.get("max_position_embeddings")
    if any(v is not None and (type(v) is not int or v <= 0) for v in (width, max_len)):
        raise ValueError("HF 模型维度或上下文配置无效。")
    warnings = []
    if cfg.get("auto_map"):
        warnings.append("此模型声明了自定义代码，浮点对照只使用本地内置架构。")
    if max_len and context > max_len:
        warnings.append("配置的上下文大于 max_position_embeddings，请检查模型的扩展方式。")
    if not width or family == "unknown":
        warnings.append("未读到完整的模型架构或隐藏层宽度。")
    schedule = []
    for i, rate in enumerate(rates):
        reason = ""
        if i >= budget:
            status = "budget"
        elif (
            rate and target == "rk3588" and dtype == "w8a8" and family == "llama" and width and width % 128
        ):
            # RKLLM 1.3.1 exits with status 0 before writing scores on SmolLM2-135M.
            status = "blocked"
            reason = f"隐藏层宽度 {width} 不能被 128、256 或 512 整除。请使用 hybrid_rate=0。"
        else:
            status = "planned"
        schedule.append({"hybrid_rate": rate, "status": status, "reason": reason})
    return {
        "kind": "rkllm_preflight",
        "schema_version": 1,
        "version": VERSION,
        "architecture": family,
        "hidden_size": width,
        "template": recommended_template(hf),
        "target": target,
        "quantized_dtype": dtype,
        "num_npu_core": cores,
        "max_context": context,
        "budget": budget,
        "schedule": schedule,
        "warnings": warnings,
        "passed": not any(v["status"] == "blocked" for v in schedule),
    }


def inspect(model, *, reference=None, **kwargs):
    source, hf, gguf = source_paths(model, reference)
    if not (hf / "config.json").is_file() or not any(hf.glob("*.safetensors")):
        raise ValueError("需要本机 config.json 和 safetensors 浮点权重。")
    settings = probe(hf, **kwargs)
    if gguf:
        from .learning.gguf import inspect_file

        meta = inspect_file(source)
        if settings["hidden_size"] and settings["hidden_size"] != meta["width"]:
            raise ValueError("GGUF 与浮点参考模型隐藏层宽度不符。")
        if (
            settings["architecture"] in {"qwen2", "qwen3", "llama"}
            and settings["architecture"] != meta["architecture"]
        ):
            raise ValueError("GGUF 与浮点参考模型架构不一致。")
        vocab = _metadata(hf, "config.json").get("vocab_size")
        if type(vocab) is int and vocab != meta["vocab"]:
            raise ValueError("GGUF 与浮点参考模型的词表大小不一致。")
        settings["gguf"] = {
            "architecture": meta["architecture"],
            "width": meta["width"],
            "vocab": meta["vocab"],
        }
    return settings


def question_key(value):
    """Discard a single known chat wrapper, keeping the actual prompt unchanged for inference."""
    for start, end in (("<|im_start|>user\n", "<|im_end|>"), (USER, ASSISTANT)):
        if value.count(start) == 1:
            body, sep, _ = value.partition(start)[2].partition(end)
            if sep:
                value = body
                break
    key = " ".join(unicodedata.normalize("NFKC", value).casefold().split())
    if not key:
        raise ValueError("问答模板内的问题为空。")
    return key


def render(text, template):
    if any(k in text for k in (USER, ASSISTANT, BOS, "<|im_start|>", "<|im_end|>", "<think>", "</think>")):
        raise ValueError("请提供未套用对话模板的原始问题。")
    if template == "deepseek-r1":
        return BOS + USER + text + ASSISTANT + "<think>\n\n</think>\n\n"
    if template in ("smollm2", "chatml"):
        prefix = f"<|im_start|>system\n{SMOL}<|im_end|>\n" if template == "smollm2" else ""
        return prefix + f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
    if template == "plain":
        return text
    raise ValueError("未支持的问答模板。")


def prepare(calibration, holdout, output, *, template):
    from .deployment import directory
    from .llm_study import datasets
    from .recipe import write_json_new

    cal, held, source = datasets(read_json(calibration), read_json(holdout))

    def convert(rows):
        return [{"input": render(r["input"], template), "target": r["target"]} for r in rows]

    cal, held, stats = datasets(convert(cal), convert(held))
    with directory(output) as stage:
        write_json_new(stage / "calibration.json", cal)
        write_json_new(stage / "holdout.json", held)
        write_json_new(
            stage / "data.json",
            {
                "schema_version": 1,
                "kind": "rkllm_data",
                "template": template,
                "source": source,
                "datasets": stats,
            },
        )
    return Path(output) / "data.json"
