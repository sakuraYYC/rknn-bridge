"""Short-lived, authenticated llama.cpp instances, bound to one local model contract."""

import hashlib
import http.client
import json
import math
import os
import secrets
import shutil
import socket
import subprocess
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..fingerprints import file_digest
from ..json_input import canonical_digest, parse_json
from . import models
from .handoff import dedicated

# Public compatibility constants for the original 0.10 learning bank.
BASE_SHA, BASE_SIZE = models.BASE_SHA, models.BASE_SIZE
WIDTH, VOCAB = models.DEFAULT.width, models.DEFAULT.vocab
YES, NO = models.DEFAULT.yes, models.DEFAULT.no
MAX_RESPONSE = 4 * 1024 * 1024


class Cancelled(Exception):
    pass


def interrupted(event):
    if event is not None and event.is_set():
        raise Cancelled("学习任务已取消。")


@dataclass(frozen=True)
class Runtime:
    model: Path
    binary: Path
    backend: Path | None = None
    spec: models.Model = models.DEFAULT

    @classmethod
    def locate(cls, binding=None):
        if binding and binding.spec.kind == "ollama":
            from .ollama import Ollama

            return Ollama(binding)
        spec = binding.spec if binding else models.DEFAULT
        folder = Path(os.environ.get("OLLAMA_MODELS") or Path.home() / ".ollama" / "models")
        if binding and binding.path:
            model = binding.path
        elif spec == models.DEFAULT:
            model = Path(os.environ.get("RKNN_QWEN_GGUF") or folder / "blobs" / ("sha256-" + BASE_SHA))
        else:
            raise ValueError("未绑定此模型的本机 GGUF 文件。")
        binary = os.environ.get("RKNN_LLAMA_SERVER") or shutil.which("llama-server")
        if not model.is_file() or model.stat().st_size != spec.size:
            if spec == models.DEFAULT:
                raise ValueError("请设置 RKNN_QWEN_GGUF 或选择其他本地模型。")
            raise ValueError("本机 GGUF 已移除或大小不符，请重新登记正确的权重。")
        if not binary or not Path(binary).is_absolute() or not Path(binary).is_file():
            raise ValueError("需要 llama-server 的绝对路径。请设置 RKNN_LLAMA_SERVER。")
        plugin = os.environ.get("RKNN_LEARN_BACKEND")
        if plugin and (not Path(plugin).is_absolute() or not Path(plugin).is_file()):
            raise ValueError("RKNN_LEARN_BACKEND 需要本机 ggml 后端库的绝对路径。")
        return cls(
            model.resolve(), Path(binary).resolve(), Path(plugin).resolve() if plugin else None, spec
        )

    def verify(self, cancel=None):
        digest = hashlib.sha256()
        with self.model.open("rb") as stream:
            while block := stream.read(8 * 1024 * 1024):
                interrupted(cancel)
                digest.update(block)
        if digest.hexdigest() != self.spec.sha256:
            raise ValueError("底座权重指纹不符。不能加载或训练此适配器。")
        if self.spec != models.DEFAULT:
            from .gguf import inspect_file

            inspected = models.from_gguf(
                inspect_file(self.model), self.model.stat().st_size, digest.hexdigest(), self.spec.kind
            )
            if inspected != self.spec:
                raise ValueError("底座声明与本机 GGUF 实际结构不符。")
        return self.signature()

    def signature(self):
        libs = [self.binary]
        if self.backend:
            libs.append(self.backend)
        for name in ("libllama.dll", "libllama-server-impl.dll", "ggml.dll", "libllama.so", "libggml.so"):
            path = self.binary.parent / name
            if path.is_file():
                libs.append(path)
        identity = BASE_SHA if self.spec == models.DEFAULT else self.spec.record()
        return canonical_digest([identity, *[file_digest(p) for p in libs]])

    @contextmanager
    def open(self, *, embeddings=False, adapter=None, cancel=None):
        interrupted(cancel)
        if embeddings and adapter:
            raise ValueError("学习输入必须来自冻结底座。")
        delta = None
        if self.spec.external:
            embeddings = True
            if adapter:
                from .head import decode

                delta = decode(adapter, file_digest(adapter), self.spec)
                adapter = None
        # Ignore ambient model, URL, RPC and API-key flags. The server has no UI or remote model.
        env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_ARG_", "GGML_", "HF_"))}
        env["HF_HUB_OFFLINE"] = "1"
        if self.backend:
            env["PATH"] = str(self.backend.parent) + os.pathsep + env.get("PATH", "")
            env["GGML_BACKEND_PATH"] = str(self.backend)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        with dedicated(self.spec.sha256), tempfile.TemporaryDirectory(prefix="rknn-gguf-") as folder:
            key = secrets.token_hex(32)
            auth = Path(folder) / "access"
            auth.write_text(key + "\n", encoding="ascii")
            command = [
                str(self.binary),
                "-m",
                str(self.model),
                "--offline",
                "--no-webui",
                "--no-warmup",
                "-c",
                "1024",
                "-b",
                "512",
                "-ub",
                "512",
                "-np",
                "1",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--api-key-file",
                str(auth),
            ]
            if embeddings:
                command += ["--embeddings", "--pooling", "last", "--embd-normalize", "-1"]
            if adapter:
                command += ["--lora", str(Path(adapter).resolve(strict=True))]
            with subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                cwd=folder,
                env=env,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ) as proc:
                engine = Engine(port, key, cancel, self.spec, delta)
                try:
                    deadline = time.monotonic() + 100
                    while True:
                        interrupted(cancel)
                        if proc.poll() is not None:
                            raise RuntimeError(
                                f"llama-server 启动失败（{proc.returncode}），请检查运行库、显存和参数支持。"
                            )
                        if time.monotonic() >= deadline:
                            raise RuntimeError("等待本机推理引擎启动超时。")
                        try:
                            if engine.request("/health", timeout=1).get("status") == "ok":
                                break
                        except (OSError, http.client.HTTPException):
                            pass
                        time.sleep(0.12)
                    if not self.spec.external:
                        for letter, token in (("A", self.spec.yes), ("B", self.spec.no)):
                            # SentencePiece may prepend a space to an isolated letter.
                            word = engine.request("/detokenize", {"tokens": [token]})
                            if word.get("content") != letter:
                                raise RuntimeError("输出词元与模型词表不匹配，请尝试独立排序层。")
                    yield engine
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=8)
                        except subprocess.TimeoutExpired:
                            proc.kill()


class Engine:
    def __init__(self, port, key, cancel, spec=models.DEFAULT, delta=None):
        self.port, self.key, self.cancel = port, key, cancel
        self.spec, self.delta = spec, delta

    def request(self, route, payload=None, timeout=45):
        interrupted(self.cancel)
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            conn.request(
                "GET" if payload is None else "POST",
                route,
                None if payload is None else json.dumps(payload, allow_nan=False).encode(),
                {"Content-Type": "application/json", "Authorization": "Bearer " + self.key},
            )
            response = conn.getresponse()
            if response.status == 503 and route == "/health":
                raise ConnectionError()
            if response.status != 200:
                raise ValueError(f"本机推理引擎返回 HTTP {response.status}，请确认支持请求的模式。")
            raw = response.read(MAX_RESPONSE + 1)
            if len(raw) > MAX_RESPONSE:
                raise ValueError("本机推理响应过大。")
            return parse_json(raw.decode("utf8"))
        finally:
            conn.close()

    def features(self, prompts):
        rows = self.request(
            "/embedding", {"content": [models.render(p, self.spec) for p in prompts], "embd_normalize": -1}
        )
        if (
            not isinstance(rows, list)
            or len(rows) != len(prompts)
            or not 1 <= len(prompts) <= 4
            or sorted(r["index"] for r in rows) != list(range(len(prompts)))
        ):
            raise ValueError("本机推理引擎返回的特征数目或顺序不符。")
        vectors = np.asarray(
            [r["embedding"] for r in sorted(rows, key=lambda r: r["index"])], dtype=np.float32
        )
        if vectors.shape == (len(rows), 1, self.spec.width):
            vectors = vectors[:, 0, :]
        if self.spec.external:
            return normalized(vectors, len(rows), self.spec.width)
        if (
            vectors.shape != (len(rows), self.spec.width)
            or not np.isfinite(vectors).all()
            or not np.all((np.linalg.norm(vectors, axis=1) > 2) & (np.linalg.norm(vectors, axis=1) < 1e5))
        ):
            raise ValueError(f"本机模型未返回有效的 {self.spec.width} 维末位置原始激活。")
        return vectors

    def logit(self, prompt):
        if self.spec.external:
            return 0.0 if self.delta is None else float(self.features([prompt])[0] @ self.delta)
        yes, no = self.spec.yes, self.spec.no
        # Equal bias keeps both tokens in the top two. The difference and the conditional
        # probability are unchanged. Never use a sampled letter as the training signal.
        response = self.request(
            "/completion",
            {
                "prompt": models.render(prompt, self.spec),
                "n_predict": 1,
                "temperature": 1.0,
                "seed": 9,
                "cache_prompt": False,
                "samplers": ["temperature"],
                "top_k": 0,
                "top_p": 1.0,
                "min_p": 0.0,
                "grammar": "root ::= [AB]",
                "n_probs": 2,
                "post_sampling_probs": True,
                "logit_bias": [[yes, 50], [no, 50]],
            },
        )
        if response.get("truncated") is not False:
            raise ValueError("预测提示被截断。")
        top = response["completion_probabilities"][0]["top_probs"]
        probs = {p["id"]: p["prob"] for p in top}
        if (
            len(top) != 2
            or set(probs) != {yes, no}
            or any(type(v) not in (float, int) or not 0 < v <= 1 for v in probs.values())
            or not math.isclose(sum(probs.values()), 1.0, abs_tol=1e-5)
        ):
            raise ValueError("本机推理引擎没有返回完整的 A/B 条件概率。")
        return math.log(probs[yes]) - math.log(probs[no])


def normalized(vectors, count, width):
    if vectors.shape != (count, width) or not np.isfinite(vectors).all():
        raise ValueError("本机模型返回的向量维度、顺序或数值不正确。")
    norms = np.linalg.norm(vectors.astype(np.float64), axis=1, keepdims=True)
    if not np.all((norms > 1e-8) & (norms < 1e7)):
        raise ValueError("本机模型返回了无效特征。")
    return (vectors * (32.0 / norms)).astype(np.float32)


def diagnose(cancel=None, binding=None):
    """Check the *effect* of a known update in a temporary runtime before any training."""
    from . import head
    from .samples import _prompt

    engine = Runtime.locate(binding) if binding else Runtime.locate()
    spec = models.of(engine)
    signature = engine.verify(cancel)
    prompt = _prompt(3, {"rmse": [0.01]}, ["mm", "shape"])
    with engine.open(embeddings=True, cancel=cancel) as client:
        x = client.features([prompt])[0].astype(np.float64)
    with engine.open(cancel=cancel) as client:
        before = client.logit(prompt)
    delta = (0.75 * x / (x @ x)).astype("<f2")
    with tempfile.TemporaryDirectory(prefix="rknn-probe-") as folder:
        adapter = Path(folder) / spec.artifact
        adapter.write_bytes(head.encode(delta, spec))
        with engine.open(adapter=adapter, cancel=cancel) as client:
            shift = client.logit(prompt) - before
    expected = float(x @ delta)
    if not math.isclose(shift, expected, abs_tol=0.10) or engine.signature() != signature:
        raise ValueError("底座与适配器联测失败，请核对运行库、特征提取和输出层支持。")
    return {
        "base_sha256": spec.sha256,
        "engine_sha256": signature,
        "id": spec.key,
        "kind": spec.kind,
        "width": spec.width,
        "tokens": [] if spec.external else [spec.yes, spec.no],
        "expected_shift": expected,
        "actual_shift": shift,
        "ready": True,
    }
