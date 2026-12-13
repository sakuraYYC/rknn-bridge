"""A short-lived, authenticated llama.cpp instance for the exact local Qwen3 8B GGUF."""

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
from .handoff import dedicated

# Output-head rows and token IDs must never be reused with a different base.
BASE_SHA = "a3de86cd1c132c822487ededd47a324c50491393e6565cd14bafa40d0b8e686f"
BASE_SIZE = 5_225_374_496
WIDTH = 4096
VOCAB = 151936
YES, NO = 32, 33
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

    @classmethod
    def locate(cls):
        models = Path(os.environ.get("OLLAMA_MODELS") or Path.home() / ".ollama" / "models")
        model = Path(os.environ.get("RKNN_QWEN_GGUF") or models / "blobs" / ("sha256-" + BASE_SHA))
        binary = os.environ.get("RKNN_LLAMA_SERVER") or shutil.which("llama-server")
        if not model.is_file() or model.stat().st_size != BASE_SIZE:
            raise ValueError("需要匹配的本机 Qwen3 8B Q4_K_M 权重。请设置 RKNN_QWEN_GGUF。")
        if not binary or not Path(binary).is_absolute() or not Path(binary).is_file():
            raise ValueError("需要 llama-server 的绝对路径。请设置 RKNN_LLAMA_SERVER。")
        plugin = os.environ.get("RKNN_LEARN_BACKEND")
        if plugin and (not Path(plugin).is_absolute() or not Path(plugin).is_file()):
            raise ValueError("RKNN_LEARN_BACKEND 需要本机 ggml 后端库的绝对路径。")
        return cls(model.resolve(), Path(binary).resolve(), Path(plugin).resolve() if plugin else None)

    def verify(self, cancel=None):
        digest = hashlib.sha256()
        with self.model.open("rb") as stream:
            while block := stream.read(8 * 1024 * 1024):
                interrupted(cancel)
                digest.update(block)
        if digest.hexdigest() != BASE_SHA:
            raise ValueError("Qwen3 权重指纹不符。不能加载或训练此适配器。")
        return self.signature()

    def signature(self):
        libs = [self.binary]
        if self.backend:
            libs.append(self.backend)
        for name in ("libllama.dll", "libllama-server-impl.dll", "ggml.dll", "libllama.so", "libggml.so"):
            path = self.binary.parent / name
            if path.is_file():
                libs.append(path)
        return canonical_digest([BASE_SHA, *[file_digest(p) for p in libs]])

    @contextmanager
    def open(self, *, embeddings=False, adapter=None, cancel=None):
        interrupted(cancel)
        if embeddings and adapter:
            raise ValueError("学习输入必须来自冻结底座。")
        # Ignore ambient model, URL, RPC and API-key flags. The server has no UI or remote model.
        env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_ARG_", "GGML_", "HF_"))}
        env["HF_HUB_OFFLINE"] = "1"
        if self.backend:
            env["PATH"] = str(self.backend.parent) + os.pathsep + env.get("PATH", "")
            env["GGML_BACKEND_PATH"] = str(self.backend)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        with dedicated(BASE_SHA), tempfile.TemporaryDirectory(prefix="rknn-qwen-") as folder:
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
                engine = Engine(port, key, cancel)
                try:
                    deadline = time.monotonic() + 100
                    while True:
                        interrupted(cancel)
                        if proc.poll() is not None:
                            raise RuntimeError(
                                f"llama-server 启动失败（{proc.returncode}），请检查运行库、显存和参数支持。"
                            )
                        if time.monotonic() >= deadline:
                            raise RuntimeError("等待本机 Qwen3 启动超时。")
                        try:
                            if engine.request("/health", timeout=1).get("status") == "ok":
                                break
                        except (OSError, http.client.HTTPException):
                            pass
                        time.sleep(0.12)
                    for letter, token in (("A", YES), ("B", NO)):
                        if engine.request("/tokenize", {"content": letter, "add_special": False}).get(
                            "tokens"
                        ) != [token]:
                            raise RuntimeError("Qwen3 词表与适配器不匹配。")
                    yield engine
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=8)
                        except subprocess.TimeoutExpired:
                            proc.kill()


class Engine:
    def __init__(self, port, key, cancel):
        self.port, self.key, self.cancel = port, key, cancel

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
        rows = self.request("/embedding", {"content": prompts, "embd_normalize": -1})
        if (
            not isinstance(rows, list)
            or len(rows) != len(prompts)
            or not 1 <= len(prompts) <= 4
            or sorted(r["index"] for r in rows) != list(range(len(prompts)))
        ):
            raise ValueError("本机 Qwen3 返回的特征数目或顺序不符。")
        vectors = np.asarray(
            [r["embedding"] for r in sorted(rows, key=lambda r: r["index"])], dtype=np.float32
        )
        if vectors.shape == (len(rows), 1, WIDTH):
            vectors = vectors[:, 0, :]
        if (
            vectors.shape != (len(rows), WIDTH)
            or not np.isfinite(vectors).all()
            or not np.all((np.linalg.norm(vectors, axis=1) > 2) & (np.linalg.norm(vectors, axis=1) < 1e5))
        ):
            raise ValueError("Qwen3 未返回有效的 4096 维末位置原始激活。")
        return vectors

    def logit(self, prompt):
        # Equal bias keeps both tokens in the top two. The difference and the conditional
        # probability are unchanged. Never use a sampled letter as the training signal.
        response = self.request(
            "/completion",
            {
                "prompt": prompt,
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
                "logit_bias": [[YES, 50], [NO, 50]],
            },
        )
        if response.get("truncated") is not False:
            raise ValueError("预测提示被截断。")
        top = response["completion_probabilities"][0]["top_probs"]
        probs = {p["id"]: p["prob"] for p in top}
        if (
            len(top) != 2
            or set(probs) != {YES, NO}
            or any(type(v) not in (float, int) or not 0 < v <= 1 for v in probs.values())
            or not math.isclose(sum(probs.values()), 1.0, abs_tol=1e-5)
        ):
            raise ValueError("本机推理引擎没有返回完整的 A/B 条件概率。")
        return math.log(probs[YES]) - math.log(probs[NO])


def diagnose(cancel=None):
    """Exercise both native modes on a fixed, non-user prompt, never saving its activation."""
    from .samples import _prompt

    engine = Runtime.locate()
    signature = engine.verify(cancel)
    prompt = _prompt(3, {"rmse": [0.01]}, ["mm", "shape"])
    with engine.open(embeddings=True, cancel=cancel) as client:
        client.features([prompt])
    with engine.open(cancel=cancel) as client:
        client.logit(prompt)
    return {
        "base_sha256": BASE_SHA,
        "engine_sha256": signature,
        "width": WIDTH,
        "tokens": [YES, NO],
        "ready": True,
    }
