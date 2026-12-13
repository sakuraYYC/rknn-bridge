"""Immutable training contracts. Model paths and display names are not part of a receipt."""

import re
from dataclasses import asdict, dataclass
from pathlib import Path

from ..json_input import canonical_digest
from .gguf import MAX_VOCAB, MAX_WIDTH

BASE_SHA = "a3de86cd1c132c822487ededd47a324c50491393e6565cd14bafa40d0b8e686f"
BASE_SIZE = 5_225_374_496
HEX = re.compile(r"[a-f0-9]{64}")
ARCH = re.compile(r"[a-z0-9][a-z0-9_.-]{0,47}")
NATIVE = {"qwen2", "qwen3", "llama", "mistral", "phi3"}


@dataclass(frozen=True)
class Model:
    sha256: str
    size: int
    architecture: str
    width: int
    vocab: int
    kind: str
    style: str
    yes: int | None = None
    no: int | None = None

    def __post_init__(self):
        if not (
            isinstance(self.sha256, str)
            and HEX.fullmatch(self.sha256)
            and type(self.size) is int
            and 1 <= self.size < 2**53
            and isinstance(self.architecture, str)
            and ARCH.fullmatch(self.architecture)
            and type(self.width) is int
            and 16 <= self.width <= MAX_WIDTH
            and type(self.vocab) is int
            and 0 <= self.vocab <= MAX_VOCAB
            and self.kind in ("lora", "head", "ollama")
            and self.style in ("qwen3", "chatml", "deepseek-r1", "plain")
        ):
            raise ValueError("底座指纹、架构、训练方式或特征维度无效。")
        if self.kind == "lora":
            if (
                self.architecture not in NATIVE
                or type(self.yes) is not int
                or type(self.no) is not int
                or self.yes == self.no
                or not 0 <= self.yes < self.vocab
                or not 0 <= self.no < self.vocab
                or self.style not in (style_for(self.architecture), "deepseek-r1")
            ):
                raise ValueError("原生 LoRA 需要匹配的输出层、提示格式和两个不同的词元。")
        elif self.yes is not None or self.no is not None or self.style != "plain":
            raise ValueError("独立排序层不应带有输出词元或专属聊天模板。")
        if (self.kind == "ollama") != (self.vocab == 0) or self.vocab == 1:
            raise ValueError("底座的词表与接口不匹配。")

    @property
    def key(self):
        return "default" if self == DEFAULT else canonical_digest(self.record())[:24]

    @property
    def artifact(self):
        return "adapter.gguf" if self.kind == "lora" else "ranker.bin"

    @property
    def external(self):
        return self.kind != "lora"

    def record(self):
        return asdict(self)

    @classmethod
    def parse(cls, record):
        if not isinstance(record, dict) or set(record) != set(cls.__dataclass_fields__):
            raise ValueError("学习底座声明缺失或字段不完整。")
        return cls(**record)


def style_for(architecture):
    if architecture == "qwen3":
        return "qwen3"
    return "chatml" if architecture == "qwen2" else "plain"


DEFAULT = Model(BASE_SHA, BASE_SIZE, "qwen3", 4096, 151936, "lora", "qwen3", 32, 33)


@dataclass(frozen=True)
class Binding:
    spec: Model
    name: str
    path: Path | None = None

    def public(self):
        return {"id": self.spec.key, "name": self.name, **self.spec.record()}


LEGACY = Binding(DEFAULT, "Qwen3 8B · Q4_K_M")


def from_gguf(meta, size, digest, mode="auto"):
    if mode not in ("auto", "lora", "head"):
        raise ValueError("请选择 auto、lora 或 head。")
    arch = meta["architecture"]
    eligible = meta["untied"] and arch in NATIVE and meta["yes"] is not None and meta["no"] is not None
    if not eligible and mode == "lora":
        raise ValueError("该 GGUF 缺少可独立更新的受支持输出层或 A/B 词元，请选 head。")
    base = (digest, size, arch, meta["width"], meta["vocab"])
    if eligible and mode != "head":
        style = "deepseek-r1" if meta.get("deepseek") else style_for(arch)
        return Model(*base, "lora", style, meta["yes"], meta["no"])
    return Model(*base, "head", "plain")


def from_report(report):
    if report.get("schema_version") == 1 and "model" not in report:
        spec = DEFAULT
    elif report.get("schema_version") == 2 and "model" in report:
        spec = Model.parse(report["model"])
    else:
        raise ValueError("学习凭证版本与底座声明不符。")
    if spec.sha256 != report.get("base_sha256"):
        raise ValueError("报告底座与权重指纹不匹配。")
    return spec


def of(engine):
    return getattr(engine, "spec", DEFAULT)


def require_match(engine, spec):
    if of(engine) != spec:
        raise ValueError("学习库与推理底座不匹配，请切换到对应模型。")
    return engine


def render(prompt, spec):
    """Adapt only the fixed canonical task prompt. Never evaluate templates inside model files."""
    if spec.style == "qwen3":
        return prompt
    head, _, _ = prompt.partition("<|im_end|>\n<|im_start|>assistant\n")
    if spec.style == "chatml":
        return head + "<|im_end|>\n<|im_start|>assistant\n"
    question = head.partition("<|im_start|>user\n")[2] or head
    if spec.external:
        return question.partition("\n能否比最佳单组")[0]
    text = head.removeprefix("<|im_start|>system\n").replace("<|im_end|>\n<|im_start|>user\n", "\n")
    if spec.style == "deepseek-r1":
        return "<｜User｜>" + text + "<｜Assistant｜><think>\n\n</think>\n\n"
    return text + "\nAnswer:"
