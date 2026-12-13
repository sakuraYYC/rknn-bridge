"""Use a confirmed, installed Ollama model. No URL, path, pull, cloud API or remote code."""

import http.client
import json
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import lab_help
from ..fingerprints import file_digest
from ..json_input import canonical_digest, parse_json
from ..studio.files import local
from ..studio.local_models import NAME, installed
from . import handoff, head, models, runtime
from .registry import file_binding


def checked_name(value):
    if (
        not isinstance(value, str)
        or not 1 <= len(value) <= 200
        or not NAME.fullmatch(value)
        or re.search(r"(^|[:./_-])cloud(?:$|[:./_-])", value, re.I)
    ):
        raise ValueError("请选择清单中已安装的本机 Ollama 模型。")
    return value


def _installed(name, digest):
    checked_name(name)
    matches = [m for m in installed(include_embedding=True) if m["name"] == name]
    if len(matches) != 1 or digest is not None and matches[0]["digest"] != digest:
        raise ValueError("Ollama 标签已变动或模型未安装，请重新读取本机清单。")
    return matches[0]


def _metadata(name, digest):
    entry = _installed(name, digest)
    info = lab_help.model_info(name)
    caps = info.get("capabilities")
    if (
        not lab_help.is_local(info)
        or not isinstance(caps, list)
        or not set(caps).intersection({"completion", "embedding"})
    ):
        raise ValueError("仅支持本机文本生成或文本向量模型。")
    return entry, info


def _embed(name, texts):
    if not 1 <= len(texts) <= 4:
        raise ValueError("每批需传入 1 到 4 条提示。")
    body = {"model": name, "input": texts, "truncate": False, "options": {"num_ctx": 1024}}
    conn = http.client.HTTPConnection("127.0.0.1", lab_help._port(), timeout=90)
    try:
        conn.request("POST", "/api/embed", json.dumps(body).encode(), {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(
                f"本机 /api/embed 返回 HTTP {response.status}。请选择专用向量模型，或使用 GGUF 方式。"
            )
        data = response.read(runtime.MAX_RESPONSE + 1)
        if len(data) > runtime.MAX_RESPONSE:
            raise ValueError("本机向量响应过大。")
        raw = parse_json(data.decode())
    except (http.client.HTTPException, OSError) as exc:
        raise ValueError("无法连接本机 Ollama 向量服务。") from exc
    finally:
        conn.close()
    if not lab_help.is_local(raw) or raw.get("model") != name:
        raise ValueError("向量响应来自其他模型或远程服务，已停止。")
    values = raw.get("embeddings")
    if (
        not isinstance(values, list)
        or len(values) != len(texts)
        or any(
            not isinstance(row, list)
            or not 16 <= len(row) <= models.MAX_WIDTH
            or any(type(v) not in (float, int) for v in row)
            for row in values
        )
    ):
        raise ValueError("本机向量类型、数量或维度不符。")
    return runtime.normalized(np.asarray(values, dtype=np.float32), len(texts), len(values[0]))


@contextmanager
def _slot():
    if not handoff.shared():
        yield
        return
    if not handoff.SLOT.acquire(timeout=10):
        raise RuntimeError("本机模型正用于其他任务。")
    try:
        yield
    finally:
        handoff.SLOT.release()


def binding(name, digest=None, mode="auto"):
    entry, info = _metadata(name, digest)
    if mode == "embed":
        with _slot():
            vector = _embed(name, ["RKNN Bridge 本地向量检查"])[0]
        family = (info.get("details") or {}).get("family")
        if not isinstance(family, str) or not models.ARCH.fullmatch(family):
            family = "embedding"
        result = models.Binding(
            models.Model(entry["digest"], entry["bytes"], family, len(vector), 0, "ollama", "plain"), name
        )
    else:
        # A server-supplied arbitrary path must never become a file read on the host.
        # Only a hash is accepted, and only from inside the configured local blob store.
        lines = info.get("modelfile", "").splitlines()
        sha = [
            m.group(1)
            for line in lines
            if (m := re.fullmatch(r'FROM .*[\\/]sha256-([a-f0-9]{64})"?', line.strip()))
        ]
        if len(sha) != 1 or any(line.startswith("ADAPTER ") for line in lines):
            raise ValueError("未定位唯一的本机底座，请用 learn register --gguf 直接登记文件。")
        folder = Path(os.environ.get("OLLAMA_MODELS") or Path.home() / ".ollama" / "models")
        path = local(folder, "blobs", "sha256-" + sha[0], exists=False)
        if not path.is_file():
            raise ValueError("本机权重目录不匹配。请设置 OLLAMA_MODELS 或用 --gguf 指定本地文件。")
        if "completion" not in info["capabilities"] and mode == "auto":
            mode = "head"
        result = file_binding(path, name.replace("/", " · "), mode, expected=sha[0])
    _installed(name, entry["digest"])
    return result


@dataclass(frozen=True)
class Ollama:
    binding: models.Binding

    @property
    def spec(self):
        return self.binding.spec

    def signature(self):
        try:
            version = handoff._call(lab_help._port(), "/api/version").get("version")
        except (http.client.HTTPException, OSError) as exc:
            raise ValueError("读取本机 Ollama 版本失败。") from exc
        if not isinstance(version, str) or not 1 <= len(version) <= 100:
            raise ValueError("本机 Ollama 没有返回有效版本。")
        return canonical_digest(["ollama-embed-v1", self.spec.record(), version, 1024, False])

    def verify(self, cancel=None):
        runtime.interrupted(cancel)
        entry, _ = _metadata(self.binding.name, self.spec.sha256)
        if entry["bytes"] != self.spec.size:
            raise ValueError("本机 Ollama 模型大小已改变。")
        return self.signature()

    @contextmanager
    def open(self, *, embeddings=False, adapter=None, cancel=None):
        if embeddings and adapter:
            raise ValueError("不能用适配器生成训练向量。")
        delta = head.decode(adapter, file_digest(adapter), self.spec) if adapter else None
        with _slot():
            before = self.verify(cancel)
            yield Client(self.binding, delta, cancel)
            if before != self.verify(cancel):
                raise ValueError("本次推理期间 Ollama 版本已改变。")


class Client:
    def __init__(self, binding, delta, cancel):
        self.binding = binding
        self.delta = delta
        self.cancel = cancel

    def features(self, prompts):
        runtime.interrupted(self.cancel)
        spec = self.binding.spec
        _installed(self.binding.name, spec.sha256)
        values = _embed(self.binding.name, [models.render(p, spec) for p in prompts])
        if values.shape != (len(prompts), spec.width):
            raise ValueError("向量维度与本机登记不一致。")
        runtime.interrupted(self.cancel)
        return values

    def logit(self, prompt):
        return 0.0 if self.delta is None else float(self.features([prompt])[0] @ self.delta)
